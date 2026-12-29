//! Emission of the sampling strategies.

use crate::lower::emit::EmitCx;
use crate::lower::texture::{held_texel, sampled_heap_element, with_word, HeapElement};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::ops::image::ArmedOffset;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::{BResult, BuildError, OperandRule};
use crate::spirv::ids::{GlobalId, Value as SValue};
use crate::spirv::ir::{
    BinOp, Constant, Contraction, ConvOp, DerivOp, GlslOp, ImageOperands, ImageQuery, MemAccess,
    Type as SType, UnOp,
};

use crate::air::ir::ValueId;
use crate::lower::texture::TexelClass;
use crate::memory::handles::SamplerField;
use crate::metal::sampler::{SamplerUse, SamplerWord};
use crate::pipeline::sym::{CombinedSampler, SamplerRef};

use super::{
    BiasReach, CombinedImage, CubeFootprint, Hoist, Lod, MinLevel, Mixed, Offset, Pixel,
    PixelPosition, SampleOp, Sampling, Source,
};

/// The lowest exponent [`bias_gradients`] scales by: `2^-150` rounds to zero (or the smallest
/// denormal), so every scaled component is at most `2^-149` and the level is below 0.
const BIAS_EXPONENT_MIN: f32 = -150.0;

/// The highest exponent [`bias_gradients`] scales by: the scaled pair's largest component is then
/// in `[2^125, 2^126)`, finite, a level of at least 125, past any texture's top level.
const BIAS_EXPONENT_MAX: f32 = 126.0;

/// The signed 32-bit constant offset `k` (a scalar or vector).
pub(super) fn const_offset(fb: &mut FunctionBuilder<'_>, k: &[i32]) -> BResult<SValue> {
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let mut parts = Vec::with_capacity(k.len());
    for x in k {
        parts.push(fb.module().scalar_const(i32_, u64::from(*x as u32))?);
    }
    let c = match parts.as_slice() {
        [one] => *one,
        _ => {
            let n = u8::try_from(parts.len()).unwrap_or(u8::MAX);
            let ty = fb.vec_of(i32_, n)?;
            fb.module().constant(Constant::Composite {
                ty,
                parts: parts.into(),
            })?
        }
    };
    fb.module().const_value(c)
}

/// `x / size`, lane-wise, for the plane coordinate (or gradient) `x` of `lanes` components and the
/// level-0 size `size` (a `uvec` whose first `lanes` components are the plane's).
fn scale(
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    size: SValue,
    lanes: u8,
    size_lanes: u8,
) -> BResult<SValue> {
    let plane = match (lanes, size_lanes) {
        (l, s) if l == s => size,
        (1, _) => fb.composite_extract(size, &[0])?,
        (l, _) => {
            let idx: Vec<u32> = (0..u32::from(l)).collect();
            fb.vector_shuffle(size, size, &idx)?
        }
    };
    let f = fb.f32_ty()?;
    let ty = fb.vec_of(f, lanes)?;
    let fsize = fb.convert(ConvOp::ConvertUToF, plane, ty)?;
    fb.binary(BinOp::FDiv, x, fsize)
}

/// The gradients of a rule-2 sample (`Hoist`): the coordinate's derivatives in the open block,
/// scaled by `2^B` with Metal's whole reading of the bias (`metal_bias`, `bias_gradients`). The
/// arms' samplers differ, so an anisotropic one's minor axis is not told apart (the isotropic
/// route, `PrecisionNote::GradFromBias`).
pub fn hoisted_gradients(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    h: &Hoist,
) -> BResult<(SValue, SValue)> {
    let coord = cx.operand(fb, h.coord)?;
    let dx = fb.derivative(DerivOp::DPdx, coord)?;
    let dy = fb.derivative(DerivOp::DPdy, coord)?;
    let Some(bias) = h.bias else {
        return Ok((dx, dy));
    };
    let b = cx.operand(fb, bias)?;
    let b = metal_bias(fb, b)?;
    bias_gradients(fb, dx, dy, b, h.lanes)
}

/// The derivatives `(dx, dy)` of a `lanes`-float coordinate scaled by `2^bias`, the whole bias,
/// as Metal applies it (Vulkan's `Bias` operand stops at `maxSamplerLodBias`), finite for every
/// bias:
///
/// 1. `e`, the exponent of the pair's largest magnitude (`Frexp`, so `max |d| = m · 2^e` with
///    `m` in `[1/2, 1)`; 0 for a zero pair), and the pair brought to that range exactly
///    (`Ldexp(d, -e)`);
/// 2. `t = clamp(bias + e, -150, 126)`, and the normalized pair times `2^t` (`Exp2`).
///
/// Where `bias + e` is in range this is `(dx, dy) · 2^bias` (exactly for an integer bias, which
/// only moves exponents; `Exp2`'s precision otherwise), so the level is the derivatives' level
/// plus the bias. Past the range the level saturates where Metal's whole bias puts it, and the
/// pair holds no infinity (so no `0 · ∞` NaN in a zero component): at `t = 126` its largest
/// component is in `[2^125, 2^126)`, a level of at least 125, past any texture's top level, where
/// the unclamped level is too; at `t = -150` every component is zero or the smallest denormal, a
/// level below 0 (magnified), as the unclamped level is. A zero pair stays zero (magnified, as
/// `log2 0 + bias` is). A non-finite derivative is the device's, as the implicit sample's is.
pub fn bias_gradients(
    fb: &mut FunctionBuilder<'_>,
    dx: SValue,
    dy: SValue,
    bias: SValue,
    lanes: u8,
) -> BResult<(SValue, SValue)> {
    let f = fb.f32_ty()?;
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let ax = fb.glsl(GlslOp::FAbs, &[dx])?;
    let ay = fb.glsl(GlslOp::FAbs, &[dy])?;
    let pair = fb.glsl(GlslOp::FMax, &[ax, ay])?;
    let mut largest = if lanes == 1 {
        pair
    } else {
        fb.composite_extract(pair, &[0])?
    };
    for lane in 1..u32::from(lanes) {
        let x = fb.composite_extract(pair, &[lane])?;
        largest = fb.glsl(GlslOp::FMax, &[largest, x])?;
    }
    let parts = fb.glsl(GlslOp::FrexpStruct, &[largest])?;
    let e = fb.composite_extract(parts, &[1])?;
    let down = fb.unary(UnOp::SNegate, e)?;
    let down = if lanes == 1 {
        down
    } else {
        let ty = fb.vec_of(i32_, lanes)?;
        fb.composite_construct(ty, &vec![down; usize::from(lanes)])?
    };
    let nx = fb.glsl(GlslOp::Ldexp, &[dx, down])?;
    let ny = fb.glsl(GlslOp::Ldexp, &[dy, down])?;
    let ef = fb.convert(ConvOp::ConvertSToF, e, f)?;
    let t = fb.binary(BinOp::FAdd, bias, ef)?;
    let lo = fb.f32_value(f32::from_bits(BIAS_EXPONENT_MIN.to_bits()))?;
    let hi = fb.f32_value(f32::from_bits(BIAS_EXPONENT_MAX.to_bits()))?;
    let t = fb.glsl(GlslOp::FClamp, &[t, lo, hi])?;
    let scale = fb.glsl(GlslOp::Exp2, &[t])?;
    let scale = if lanes == 1 {
        scale
    } else {
        let ty = fb.vec_of(f, lanes)?;
        fb.composite_construct(ty, &vec![scale; usize::from(lanes)])?
    };
    Ok((
        fb.binary(BinOp::FMul, nx, scale)?,
        fb.binary(BinOp::FMul, ny, scale)?,
    ))
}

/// The largest magnitude [`metal_bias`] reads a bias at: past it Metal's reading is clamped to
/// its range whatever the bias, so the rounding below never leaves the `half` range.
const METAL_BIAS_REACH: f32 = 64.0;

/// Metal's reading `B` of fragment bias `b`, on the CPU: `b` rounded to the nearest `half` (ties to
/// even), floored to a multiple of `1/64`, and clamped into `[-32, 31.984375]`; a NaN stays a NaN
/// (the device's reading, unmeasured). [`metal_bias`] emits the same steps. Measured on an Apple
/// M4: every quad of five samplers' 32,768 samples biased from -40 to 40 at levels from
/// -1.5 to 11.5 reads level `lod + B`.
pub(super) fn metal_bias_of(b: f32) -> f32 {
    if b.is_nan() {
        return b;
    }
    let x = b.clamp(-METAL_BIAS_REACH, METAL_BIAS_REACH);
    let h = if x.abs() < HALF_MIN_NORMAL {
        // A `half` denormal: below `1/64` in magnitude, so only its sign matters, and it is
        // negative where `x` is below half the smallest one (a tie rounds to the even zero).
        if x < -HALF_MIN_DENORMAL / 2.0 {
            -HALF_MIN_DENORMAL
        } else {
            0.0
        }
    } else {
        f32::from_bits(half_rounded_bits(x.to_bits()))
    };
    ((h * 64.0).floor() / 64.0).clamp(METAL_BIAS_MIN, METAL_BIAS_MAX)
}

/// Metal's least and greatest bias.
const METAL_BIAS_MIN: f32 = -32.0;
const METAL_BIAS_MAX: f32 = 31.984375;

/// The smallest normal `half`, `2^-14`, and the smallest denormal one, `2^-24`.
const HALF_MIN_NORMAL: f32 = 6.103_515_6e-5;
const HALF_MIN_DENORMAL: f32 = 5.960_464_5e-8;

/// The bits of the `f32` of bits `bits`, a normal number within the `half` range, rounded to a
/// `half`'s precision, to nearest with ties to even: its 13 low mantissa bits dropped, rounding
/// up past half of them and on a tie where the kept bits are odd (a carry moves the exponent).
fn half_rounded_bits(bits: u32) -> u32 {
    let magnitude = bits & 0x7fff_ffff;
    let odd = (magnitude >> 13) & 1;
    ((magnitude + 0xfff + odd) & 0xffff_e000) | (bits & 0x8000_0000)
}

/// Emits [`metal_bias_of`] of the `f32` bias `b`, step for step, in integer and exact float
/// operations (no `OpQuantizeToF16`, whose rounding Vulkan leaves to the device): the clamp into
/// `±64`, the rounding of the bits to a `half`'s precision, the denormal range's sign, the floor at
/// `1/64` (a product by a power of two, exact), and the clamp into Metal's range; a NaN bias
/// selects itself.
pub(super) fn metal_bias(fb: &mut FunctionBuilder<'_>, b: SValue) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let u = fb.uint_ty(32)?;
    let fc = |fb: &mut FunctionBuilder<'_>, x: f32| fb.f32_value(f32::from_bits(x.to_bits()));
    let uc = |fb: &mut FunctionBuilder<'_>, x: u32| -> BResult<SValue> { fb.u32_value(x) };
    let (lo, hi) = (fc(fb, -METAL_BIAS_REACH)?, fc(fb, METAL_BIAS_REACH)?);
    let x = fb.glsl(GlslOp::FClamp, &[b, lo, hi])?;
    // The rounding of the bits ([`half_rounded_bits`]).
    let bits = fb.convert(ConvOp::Bitcast, x, u)?;
    let mask = uc(fb, 0x7fff_ffff)?;
    let magnitude = fb.binary(BinOp::BitwiseAnd, bits, mask)?;
    let sign_mask = uc(fb, 0x8000_0000)?;
    let sign = fb.binary(BinOp::BitwiseAnd, bits, sign_mask)?;
    let thirteen = uc(fb, 13)?;
    let kept = fb.binary(BinOp::ShiftRightLogical, magnitude, thirteen)?;
    let one = uc(fb, 1)?;
    let odd = fb.binary(BinOp::BitwiseAnd, kept, one)?;
    let below_half = uc(fb, 0xfff)?;
    let up = fb.binary(BinOp::IAdd, magnitude, below_half)?;
    let up = fb.binary(BinOp::IAdd, up, odd)?;
    let keep = uc(fb, 0xffff_e000)?;
    let rounded = fb.binary(BinOp::BitwiseAnd, up, keep)?;
    let rounded = fb.binary(BinOp::BitwiseOr, rounded, sign)?;
    let h = fb.convert(ConvOp::Bitcast, rounded, f)?;
    // The `half` denormal range: its sign alone.
    let magnitude_f = fb.glsl(GlslOp::FAbs, &[x])?;
    let min_normal = fc(fb, HALF_MIN_NORMAL)?;
    let small = fb.binary(BinOp::FOrdLessThan, magnitude_f, min_normal)?;
    let tie = fc(fb, -HALF_MIN_DENORMAL / 2.0)?;
    let negative = fb.binary(BinOp::FOrdLessThan, x, tie)?;
    let (denormal, zero) = (fc(fb, -HALF_MIN_DENORMAL)?, fc(fb, 0.0)?);
    let tiny = fb.select(negative, denormal, zero)?;
    let h = fb.select(small, tiny, h)?;
    // The floor at `1/64` and Metal's range.
    let (sixty_four, sixty_fourth) = (fc(fb, 64.0)?, fc(fb, 1.0 / 64.0)?);
    let steps = fb.binary(BinOp::FMul, h, sixty_four)?;
    let steps = fb.glsl(GlslOp::Floor, &[steps])?;
    let reading = fb.binary(BinOp::FMul, steps, sixty_fourth)?;
    let (min, max) = (fc(fb, METAL_BIAS_MIN)?, fc(fb, METAL_BIAS_MAX)?);
    let reading = fb.glsl(GlslOp::FClamp, &[reading, min, max])?;
    let nan = fb.unary(UnOp::IsNan, b)?;
    fb.select(nan, b, reading)
}

/// The gradients through which a device's anisotropic filter reads Metal's level of a fragment
/// sample of a 2D plane biased by Metal's `bias` (`B`, [`metal_bias`]) through an anisotropic
/// sampler: the coordinate's derivatives `dx`, `dy` (2 floats each) with the shorter, in texels of
/// the level-0 size `size` (a `uvec` whose first two components are the plane's), scaled by `2^B`
/// but held at least at a sixteenth of the longer, and the longer kept, raised to the shorter's new
/// length where that passes it.
///
/// Metal's level of such a sample is `max(log2 minor + B, log2 major - log2 maxAnisotropy)`, the
/// bias shifting the footprint's minor axis alone (an Apple M4: every one of 32,768 quads of a 16x
/// anisotropic trilinear sampler within 0.06 of a level, biases from -40 to 40, footprints to 32 to
/// 1; scaling both axes by `2^B` misses 15,791). A device's anisotropic level of the pair is
/// `max(log2 shorter, log2 longer - log2 maxAnisotropy)` with its own anisotropy, so the pair gives
/// Metal's level where `minor + B` stays below the major axis, and the isotropic `minor + B` past
/// it, as Metal's rule does. The floor at a sixteenth of the longer, Metal's greatest
/// `maxAnisotropy`, moves no level a device clamping the pair's ratio at its anisotropy (at
/// most 16) reads, and keeps the ratio within 16 for a device that mishandles a greater one: x86-64
/// lavapipe read levels up to 10 below Metal's on 1,343 of 32,768 quads, every one of a ratio past
/// 4,564, where its explicit-gradient samples of ratios up to 32 are within 0.08 of Metal's. A
/// shorter that vanishes there (at most `2^-100` of the floor) is replaced by the longer's
/// perpendicular in texels at the floor's length. `Exp2`'s precision and the device's level
/// arithmetic are the device's (`PrecisionNote::GradFromBias`).
pub(super) fn axis_gradients(
    fb: &mut FunctionBuilder<'_>,
    (dx, dy): (SValue, SValue),
    bias: SValue,
    size: SValue,
    size_lanes: u8,
) -> BResult<(SValue, SValue)> {
    scaled_axis_gradients(
        fb,
        (dx, dy),
        |fb| fb.glsl(GlslOp::Exp2, &[bias]),
        size,
        size_lanes,
    )
}

/// [`axis_gradients`] with the bias's scale `2^B` emitted by `scale` where the sequence first
/// reads it: the device's `Exp2` there, and in the interpreter's test, which leaves `Exp2`
/// unmodelled (its precision is the device's), an exact `2^B` read from the test's input.
fn scaled_axis_gradients(
    fb: &mut FunctionBuilder<'_>,
    (dx, dy): (SValue, SValue),
    scale: impl FnOnce(&mut FunctionBuilder<'_>) -> BResult<SValue>,
    size: SValue,
    size_lanes: u8,
) -> BResult<(SValue, SValue)> {
    let f = fb.f32_ty()?;
    let v2 = fb.vec_of(f, 2)?;
    let plane = match size_lanes {
        2 => size,
        _ => fb.vector_shuffle(size, size, &[0, 1])?,
    };
    let texels = fb.convert(ConvOp::ConvertUToF, plane, v2)?;
    let tx = fb.binary(BinOp::FMul, dx, texels)?;
    let ty = fb.binary(BinOp::FMul, dy, texels)?;
    let lx = fb.glsl(GlslOp::Length, &[tx])?;
    let ly = fb.glsl(GlslOp::Length, &[ty])?;
    let x_shorter = fb.binary(BinOp::FOrdLessThanEqual, lx, ly)?;
    let shorter_len = fb.glsl(GlslOp::FMin, &[lx, ly])?;
    let longer_len = fb.glsl(GlslOp::FMax, &[lx, ly])?;
    let bool_ = fb.module().ty(SType::Bool)?;
    let b2 = fb.vec_of(bool_, 2)?;
    let pick = fb.composite_construct(b2, &[x_shorter, x_shorter])?;
    let shorter = fb.select(pick, dx, dy)?;
    let longer = fb.select(pick, dy, dx)?;
    let scale = scale(fb)?;
    let scaled = fb.binary(BinOp::VectorTimesScalar, shorter, scale)?;
    let reach = fb.binary(BinOp::FMul, shorter_len, scale)?;
    // The floor: a sixteenth of the longer, where the scaled shorter falls below it, as the
    // unscaled shorter brought to that length, or, where it vanishes, the longer's perpendicular
    // in texels, `(-l_y · h / w, l_x · w / h) / 16`, whose texel length is the floor too.
    let sixteenth = fb.f32_value(f32::from_bits((1.0f32 / 16.0).to_bits()))?;
    let floor_len = fb.binary(BinOp::FMul, longer_len, sixteenth)?;
    let below = fb.binary(BinOp::FOrdLessThan, reach, floor_len)?;
    let tiny = fb.f32_value(f32::from_bits(2f32.powi(-100).to_bits()))?;
    let least = fb.binary(BinOp::FMul, floor_len, tiny)?;
    let vanishes = fb.binary(BinOp::FOrdLessThanEqual, shorter_len, least)?;
    let lift = fb.binary(BinOp::FDiv, floor_len, shorter_len)?;
    let lifted = fb.binary(BinOp::VectorTimesScalar, shorter, lift)?;
    let (w, h) = (
        fb.composite_extract(texels, &[0])?,
        fb.composite_extract(texels, &[1])?,
    );
    let (lx_, ly_) = (
        fb.composite_extract(longer, &[0])?,
        fb.composite_extract(longer, &[1])?,
    );
    let h_w = fb.binary(BinOp::FDiv, h, w)?;
    let w_h = fb.binary(BinOp::FDiv, w, h)?;
    let px = fb.binary(BinOp::FMul, ly_, h_w)?;
    let px = fb.unary(UnOp::FNegate, px)?;
    let py = fb.binary(BinOp::FMul, lx_, w_h)?;
    let perpendicular = fb.composite_construct(v2, &[px, py])?;
    let perpendicular = fb.binary(BinOp::VectorTimesScalar, perpendicular, sixteenth)?;
    let lifted = fb.select(vanishes, perpendicular, lifted)?;
    let shorter = fb.select(below, lifted, scaled)?;
    // The longer's raise: `max(1, shorter · 2^B / longer)`, 1 for a zero pair.
    let ratio = fb.binary(BinOp::FDiv, reach, longer_len)?;
    let one = fb.f32_value(f32::from_bits(1f32.to_bits()))?;
    let raise = fb.glsl(GlslOp::FMax, &[ratio, one])?;
    let zero = fb.f32_value(f32::from_bits(0))?;
    let some = fb.binary(BinOp::FOrdGreaterThan, longer_len, zero)?;
    let raise = fb.select(some, raise, one)?;
    let longer = fb.binary(BinOp::VectorTimesScalar, longer, raise)?;
    Ok((
        fb.select(pick, shorter, longer)?,
        fb.select(pick, longer, shorter)?,
    ))
}

/// Metal's footprint of the explicit gradients `dx`, `dy` of cube direction `p`, in the form
/// `form` names: the gradients from which the device's rule reads it.
///
/// **Metal's rule** (an Apple M3 Max under macOS 27.0.1, the oracle; the Apple M4 under macOS 27
/// read alike, its earlier probes): Metal drops each gradient's component on the direction's major
/// axis `a` (the face normal), its share of the projection's quotient included, and reads the
/// face's two tangent components `g[s]` and `g[t]`, on the axes of the face's `s_c` and `t_c`
/// (Vulkan's "Cube Map Face Selection" table, which Metal's faces follow), over `2 |m_a|`. A
/// probe of 12,288 lanes a sampler (random directions on every face at `|m_a|` of 0.5, 1 and 2,
/// random gradients; isotropic, anisotropic of degree 2 to 16, nearest and linear mip filters, a
/// 64x64 `RGBA8Unorm` cube of seven levels) found the cube's sample, on every lane whose filter
/// stays inside the face, equal to the sample of a 2D array holding the faces at the face
/// coordinate with the face gradients `(σ_s g[s], σ_t g[t]) / (2 |m_a|)` (`σ` the signs of the
/// table's `s_c` and `t_c`) through an isotropic sampler, and through an anisotropic one with
/// `dPdx`'s `t` component and `dPdy`'s `s` component times `ρ = σ_s σ_t` (-1 on the `-x`, `-y` and
/// `+z` faces, whose ellipse Metal mirrors); every lane's sample with the normal component zeroed
/// equal to its own.
///
/// - [`CubeFootprint::Length`] (an isotropic sampler): each gradient's two tangent components
///   combined by Metal's length, `max(M + 3m/16, 49M/64 + 21m/32)` of the larger and smaller
///   magnitude (Metal's gradient length, measured on 2D textures; [`metal_length`]), on the
///   tangent `(a + 2) mod 3` alone. Vulkan's rule ("Cube Map Derivative Transformation") reads a gradient whose normal
///   component is zero as `∂s_c / (2 |m_a|)` and `∂t_c / (2 |m_a|)`, so the device reads Metal's
///   length whatever its approximation of a vector's (one component is nonzero); its level is its
///   own logarithm of it, where Metal's piecewise-linear one minifies only past a footprint of
///   `1 + 3/2048` (`PrecisionNote::CubeGradientFootprint`).
/// - [`CubeFootprint::Face`] (an anisotropic sampler): each gradient with its normal component
///   zeroed and Metal's mirroring applied, `(0, ρ g_y, g_z)` and `(0, g_y, ρ g_z)` on an `x` face,
///   `(g_x, 0, ρ g_z)` and `(ρ g_x, 0, g_z)` on a `y` face, `(g_x, ρ g_y, 0)` and `(ρ g_x, g_y, 0)`
///   on a `z` face (`dPdx`'s and `dPdy`'s), from which Vulkan's rule reads Metal's face gradients;
///   the device filters that ellipse by its own anisotropic rule.
///
/// The major axis is `z` over `y` over `x` at equal magnitudes, Vulkan's recommended order (Metal
/// takes `x` over `y` over `z`): at a tie the device's face is its own, and the footprint is taken
/// on the face Vulkan recommends (`PrecisionNote::DeviceSampling`). A footprint its sampler's word
/// chooses (`CubeFootprint::Word`) is [`word_footprint`]'s; it has no form of its own here.
pub(super) fn cube_footprint(
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    grads: (SValue, SValue),
    form: CubeFootprint,
) -> BResult<(SValue, SValue)> {
    match form {
        CubeFootprint::Word => Err(BuildError::Operand {
            op: crate::spv::Op::Select,
            rule: OperandRule::Arity,
        }),
        CubeFootprint::Face => face_gradients(fb, p, grads),
        CubeFootprint::Length => tangent_length(fb, p, grads),
    }
}

/// The major axis of cube direction `p`, as `bool`s: `z` where `|z|` is at least `|x|` and `|y|`,
/// else `y` where `|y|` is at least `|x|`, else `x`.
pub(super) struct Major {
    pub(super) y: SValue,
    pub(super) z: SValue,
    pub(super) y_or_z: SValue,
}

impl Major {
    pub(super) fn of(fb: &mut FunctionBuilder<'_>, p: SValue) -> BResult<Major> {
        let a = fb.glsl(GlslOp::FAbs, &[p])?;
        let [ax, ay, az] = components(fb, a)?;
        let z_x = fb.binary(BinOp::FOrdGreaterThanEqual, az, ax)?;
        let z_y = fb.binary(BinOp::FOrdGreaterThanEqual, az, ay)?;
        let z = fb.binary(BinOp::LogicalAnd, z_x, z_y)?;
        let not_z = fb.unary(UnOp::LogicalNot, z)?;
        let y_x = fb.binary(BinOp::FOrdGreaterThanEqual, ay, ax)?;
        let y = fb.binary(BinOp::LogicalAnd, not_z, y_x)?;
        let y_or_z = fb.binary(BinOp::LogicalOr, y, z)?;
        Ok(Major { y, z, y_or_z })
    }
}

/// The three components of the `vec3` `g`.
pub(super) fn components(fb: &mut FunctionBuilder<'_>, g: SValue) -> BResult<[SValue; 3]> {
    Ok([
        fb.composite_extract(g, &[0])?,
        fb.composite_extract(g, &[1])?,
        fb.composite_extract(g, &[2])?,
    ])
}

/// [`CubeFootprint::Face`]: each gradient without its normal component, `dPdx`'s `t` component
/// and `dPdy`'s `s` component times `ρ`.
fn face_gradients(
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    (dx, dy): (SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let f = fb.f32_ty()?;
    let triple = fb.vec_of(f, 3)?;
    let m = Major::of(fb, p)?;
    let zero = fb.f32_value(f32::from_bits(0))?;
    // `ρ` is -1 where `m_a` is negative on an `x` or `y` face, positive on a `z` face.
    let [px, py, pz] = components(fb, p)?;
    let pa = fb.select(m.y, py, px)?;
    let pa = fb.select(m.z, pz, pa)?;
    let negative = fb.binary(BinOp::FOrdLessThan, pa, zero)?;
    let flip = fb.binary(BinOp::LogicalNotEqual, negative, m.z)?;
    // `dx`'s `t` component takes `ρ`: `y` on an `x` or `z` face, `z` on a `y` face. `dy`'s `s`
    // component does: `z` on an `x` face, `x` on a `y` or `z` face.
    let face = |fb: &mut FunctionBuilder<'_>, g: SValue, is_dx: bool| -> BResult<SValue> {
        let [gx, gy, gz] = components(fb, g)?;
        let rho = |fb: &mut FunctionBuilder<'_>, c: SValue| -> BResult<SValue> {
            let n = fb.unary(UnOp::FNegate, c)?;
            fb.select(flip, n, c)
        };
        let rgz = rho(fb, gz)?;
        let (x_kept, y_kept, z_on_x, z_on_y) = match is_dx {
            true => (gx, rho(fb, gy)?, gz, rgz),
            false => (rho(fb, gx)?, gy, rgz, gz),
        };
        let on_x = fb.select(m.y_or_z, x_kept, zero)?;
        let on_y = fb.select(m.y, zero, y_kept)?;
        let on_z = fb.select(m.y, z_on_y, z_on_x)?;
        let on_z = fb.select(m.z, zero, on_z)?;
        fb.composite_construct(triple, &[on_x, on_y, on_z])
    };
    Ok((face(fb, dx, true)?, face(fb, dy, false)?))
}

/// [`CubeFootprint::Length`]: each gradient's two tangent components' Metal length on the
/// tangent `(a + 2) mod 3`.
fn tangent_length(
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    (dx, dy): (SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let f = fb.f32_ty()?;
    let triple = fb.vec_of(f, 3)?;
    let m = Major::of(fb, p)?;
    let zero = fb.f32_value(f32::from_bits(0))?;
    let one = |fb: &mut FunctionBuilder<'_>, g: SValue| -> BResult<SValue> {
        let [gx, gy, gz] = components(fb, g)?;
        // The face's two tangents: `y` and `z` on an `x` face, `x` and `z` on a `y` face, `x`
        // and `y` on a `z` face.
        let first = fb.select(m.y_or_z, gx, gy)?;
        let second = fb.select(m.z, gy, gz)?;
        let length = metal_length(fb, first, second)?;
        // The tangent `(a + 2) mod 3`: `z` for an `x` face, `x` for a `y` face, `y` for a `z`
        // face.
        let on_x = fb.select(m.y, length, zero)?;
        let on_y = fb.select(m.z, length, zero)?;
        let on_z = fb.select(m.y_or_z, zero, length)?;
        fb.composite_construct(triple, &[on_x, on_y, on_z])
    };
    Ok((one(fb, dx)?, one(fb, dy)?))
}

/// The footprint of a cube's explicit gradients at direction `p` through a runtime or argument
/// buffer's sampler of word `word` (a `u32`), by the word (`CubeFootprint::Word`): where it states
/// `SamplerWord::ANISOTROPIC`, the form an anisotropic constexpr sampler takes on the route, else
/// the isotropic one, each [`cube_footprint`]'s: [`CubeFootprint::Face`] and
/// [`CubeFootprint::Length`]. The device's sampler filters by the bound sampler's own anisotropy,
/// as it does a constexpr sampler's.
pub(super) fn word_footprint(
    fb: &mut FunctionBuilder<'_>,
    p: SValue,
    grads: (SValue, SValue),
    word: SValue,
) -> BResult<(SValue, SValue)> {
    let anisotropic = cube_footprint(fb, p, grads, CubeFootprint::Face)?;
    let isotropic = cube_footprint(fb, p, grads, CubeFootprint::Length)?;
    by_anisotropy(fb, word, anisotropic, isotropic)
}

/// Per gradient, `anisotropic`'s where sampler word `word` (a `u32`) states
/// `SamplerWord::ANISOTROPIC`, else `isotropic`'s ([`word_footprint`]).
pub(super) fn by_anisotropy(
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    (ax, ay): (SValue, SValue),
    (ix, iy): (SValue, SValue),
) -> BResult<(SValue, SValue)> {
    let bit = fb.u32_value(SamplerWord::ANISOTROPIC)?;
    let zero = fb.u32_value(0)?;
    let have = fb.binary(BinOp::BitwiseAnd, word, bit)?;
    let anisotropic = fb.binary(BinOp::INotEqual, have, zero)?;
    Ok((
        fb.select(anisotropic, ax, ix)?,
        fb.select(anisotropic, ay, iy)?,
    ))
}

/// The sampled image of `source` and its image facts: a combined binding's, or a heap element's
/// image (`NonUniform`) with its heap sampler.
pub(super) fn sampled_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    source: Source,
) -> BResult<(SValue, CombinedImage)> {
    let (parts, image) = sampled_parts(cx, fb, source, false)?;
    Ok((fb.sampled_image(parts.img, parts.sampler)?, image))
}

/// The image and the sampler a sampling of a source reads ([`sampled_parts`]).
#[derive(Clone, Copy)]
pub(super) struct Parts {
    pub(super) img: SValue,
    pub(super) sampler: SValue,
}

/// The parts of a sampling of heap element `element` through `sampler`, and its image facts.
fn of_element(element: &HeapElement, sampler: SValue) -> (Parts, CombinedImage) {
    let parts = Parts {
        img: element.img,
        sampler,
    };
    let image = CombinedImage {
        plane: super::plane_of(element.decl.dim),
        arrayed: element.decl.arrayed,
        texel: element.decl.texel,
    };
    (parts, image)
}

/// [`sampled_image`]'s image and sampler, before `OpSampledImage` joins them, and its image facts.
/// Where `padded`, a handle that names a padded plane
/// reads the null element (`texture::sampled_heap_element`).
pub(super) fn sampled_parts(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    source: Source,
    padded: bool,
) -> BResult<(Parts, CombinedImage)> {
    match source {
        Source::Combined(key) => {
            let (img, i) = identity_image(cx, fb, key)?;
            let sampler = identity_sampler(cx, fb, key.sampler, i.use_)?;
            Ok((Parts { img, sampler }, i.combined()))
        }
        // The slot's image, through the element of the sampler handle's table entry.
        Source::SlotSampler { key, sampler } => {
            let i = slot_sampling(cx, key.texture, key.compare)?;
            let g = sampler_array(cx, i.use_)?;
            let img = slot_image(cx, fb, key.texture, i.class)?;
            let sampler = heap_sampler(cx, fb, sampler, g)?;
            Ok((Parts { img, sampler }, i.combined()))
        }
        // The heap element through the slot's or constexpr sampler's element of the set-1 sampler
        // array of the use, as a texture slot's sampling reads it.
        Source::Heap { handle, key } => {
            let use_ = heap_use(cx, key.group, key.compare)?;
            let element = sampled_heap_element(cx, fb, (key.group, handle), padded)?;
            let sampler = identity_sampler(cx, fb, key.sampler, use_)?;
            Ok(of_element(&element, sampler))
        }
        Source::HeapSampler {
            handle,
            sampler,
            key,
        } => {
            let use_ = heap_use(cx, key.group, key.compare)?;
            let g = sampler_array(cx, use_)?;
            let element = sampled_heap_element(cx, fb, (key.group, handle), padded)?;
            let sampler = heap_sampler(cx, fb, sampler, g)?;
            Ok(of_element(&element, sampler))
        }
        // The heap element through the set-1 sampler array's element at the pushed index of the
        // candidate the handle names.
        Source::HeapArray {
            handle,
            sampler,
            key,
            ..
        } => {
            let use_ = heap_use(cx, key.group, key.compare)?;
            let g = sampler_array(cx, use_)?;
            let element = sampled_heap_element(cx, fb, (key.group, handle), padded)?;
            let index = identity_element(cx, fb, sampler, key, use_)?;
            let base = fb.module().global_value(g)?;
            let p = fb.access_chain_non_uniform(base, index)?;
            let sampler = fb.load(p, MemAccess::default())?;
            Ok(of_element(&element, sampler))
        }
    }
}

/// The sampler of another border colour beside the one a sampling of `source` reads
/// ([`sampled_parts`]), at its index of the array of its own use
/// (`SamplerUse::with_other_border`).
fn border_sampler(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    source: Source,
) -> BResult<SValue> {
    let use_ = SamplerUse::with_other_border();
    match source {
        Source::Combined(super::BindingKey { sampler, .. })
        | Source::Heap {
            key: super::HeapKey { sampler, .. },
            ..
        } => identity_sampler(cx, fb, sampler, use_),
        Source::SlotSampler { sampler, .. } | Source::HeapSampler { sampler, .. } => {
            let g = sampler_array(cx, use_)?;
            heap_sampler(cx, fb, sampler, g)
        }
        Source::HeapArray { sampler, key, .. } => {
            let g = sampler_array(cx, use_)?;
            let index = identity_element(cx, fb, sampler, key, use_)?;
            let base = fb.module().global_value(g)?;
            let p = fb.access_chain_non_uniform(base, index)?;
            fb.load(p, MemAccess::default())
        }
    }
}

/// The element of constexpr sampler array `key` that sampler handle `sampler` names (its distance
/// from the array's first candidate's handle), 0 where it names none, and whether it names one (a
/// `bool`): a handle outside the array is a switch over the candidates' null arm.
pub(super) fn array_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sampler: ValueId,
    key: super::HeapArrayKey,
) -> BResult<(SValue, SValue)> {
    let array = usize::try_from(key.array)
        .ok()
        .and_then(|a| cx.plan.families.sampler.arrays.get(a));
    let Some(array) = array else {
        return Err(cx.fail(format!("constexpr sampler array {key:?} is not planned")));
    };
    let (first, len) = (array.first, array.samplers.len());
    let len = u32::try_from(len).map_err(|_| cx.fail("a constexpr sampler array past u32"))?;
    let h = cx.operand(fb, sampler)?;
    let first = fb.u32_value(first)?;
    let i = fb.binary(BinOp::ISub, h, first)?;
    let len = fb.u32_value(len)?;
    let named = fb.binary(BinOp::ULessThan, i, len)?;
    let zero = fb.u32_value(0)?;
    Ok((fb.select(named, i, zero)?, named))
}

/// Under the identity domains, the index in the set-1 sampler array of `use_` of the candidate of
/// constexpr sampler array `key` that sampler handle `sampler` names: that candidate's pushed index
/// (`PushField::ConstexprSampler`), selected among the candidates' at run time, the first's where
/// the handle names none (whose result `sampling_value` makes zero).
fn identity_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sampler: ValueId,
    key: super::HeapArrayKey,
    use_: SamplerUse,
) -> BResult<SValue> {
    let samplers = usize::try_from(key.array)
        .ok()
        .and_then(|a| cx.plan.families.sampler.arrays.get(a))
        .map(|a| a.samplers.clone());
    let Some(samplers) = samplers else {
        return Err(cx.fail(format!("constexpr sampler array {key:?} is not planned")));
    };
    let (element, _) = array_element(cx, fb, sampler, key)?;
    let mut index = None;
    for (k, words) in (0u32..).zip(samplers) {
        let c = CombinedSampler::new(
            SamplerRef::Constexpr(words),
            use_.compare,
            use_.integer_texture,
        );
        let pushed = cx.push_field(fb, crate::pipeline::sym::PushField::ConstexprSampler(c))?;
        index = Some(match index {
            None => pushed,
            Some(v) => {
                let k = fb.u32_value(k)?;
                let is = fb.binary(BinOp::IEqual, element, k)?;
                fb.select(is, pushed, v)?
            }
        });
    }
    index.ok_or_else(|| cx.fail("a sampler array without samplers"))
}

/// The value of sampling strategy `s` in the open block; `grads` are the gradients of a rule-2
/// sample (`Lod::Hoisted`), computed by its switch-at-use where it is an arm of one. A heap
/// element's sample is zero for the null element.
pub fn sampling_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    grads: Option<(SValue, SValue)>,
) -> BResult<SValue> {
    let value = match (s.mixed, s.source.heap_element()) {
        (Mixed::Levels, Some((_, handle))) => quad_query(cx, fb, s, handle)?,
        (Mixed::Slopes(hoist), _) => sloped_sample(cx, fb, s, &hoist)?,
        _ => sampled_value(cx, fb, s, grads)?,
    };
    // A sampler handle outside a constexpr sampler array: zero, as the switch's null arm.
    if let Source::HeapArray { sampler, key, .. } = s.source {
        let (_, named) = array_element(cx, fb, sampler, key)?;
        let ty = fb.value_ty(value)?;
        let zero = fb.module().constant(Constant::Null { ty })?;
        let zero = fb.module().const_value(zero)?;
        return fb.select(named, value, zero);
    }
    Ok(value)
}

/// The implicit-level sample `s` where the pixels of a quad may name different textures or samplers
/// ([`Mixed::Slopes`]): the derivatives of the coordinate of `hoist`, taken in the open block and
/// scaled by its bias, as gradients.
fn sloped_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    hoist: &Hoist,
) -> BResult<SValue> {
    let grads = hoisted_gradients(cx, fb, hoist)?;
    let mut own = s.clone();
    if let SampleOp::Sample { lod, .. } = &mut own.op {
        *lod = Lod::Hoisted;
    }
    sampled_value(cx, fb, &own, Some(grads))
}

/// The LOD query `s` where the pixels of a quad may name different textures by `handle`: the query
/// of the texture each of the quad's lanes names, one image over the quad and so with the
/// coordinate's own derivatives, and of them the one of this pixel's texture. A lane that takes no
/// part names a texture of its own or none, whose query nothing takes.
fn quad_query(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    handle: ValueId,
) -> BResult<SValue> {
    let own = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let own = crate::lower::texture::heap_element_index(cx, fb, own)?;
    let mask = fb.u32_value(crate::pipeline::link::IDENTITY_TEXTURES - 1)?;
    let mut taken = None;
    for lane in 0..4 {
        let lane = fb.u32_value(lane)?;
        let named = fb.group_quad_broadcast(own, lane)?;
        let named = fb.binary(BinOp::BitwiseAnd, named, mask)?;
        cx.lane_handle = Some((handle, named));
        let level = sampled_value(cx, fb, s, None);
        cx.lane_handle = None;
        let level = level?;
        taken = Some(match taken {
            None => level,
            Some(other) => {
                let is = fb.binary(BinOp::IEqual, named, own)?;
                fb.select(is, level, other)?
            }
        });
    }
    taken.ok_or_else(|| cx.fail("a quad without lanes"))
}

/// [`sampling_value`] of a sampling `s`, before a constexpr sampler array's null select.
pub(super) fn sampled_value<'c>(
    cx: &mut EmitCx<'c>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    grads: Option<(SValue, SValue)>,
) -> BResult<SValue> {
    let (Some(_), Some((group, handle))) = (s.padded, s.source.heap_element()) else {
        return sampled_native(cx, fb, s, grads);
    };
    let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
    let slopes = super::extended::padded_slopes(cx, fb, s, grads)?;
    // The device's sample keeps its place, so an implicit level's derivatives stay in the
    // fragment's uniform control flow: of the null element where the handle names a plane, whose
    // value the plane's own replaces.
    let native = sampled_native(cx, fb, s, grads)?;
    let test = crate::lower::texture::padded_mark(fb, h)?;
    let plane: ArmFn<'_, EmitCx<'c>> = Box::new(move |fb, cx| {
        let v = super::extended::padded_sample(cx, fb, s, (group, h), slopes)?;
        Ok(ArmEnd::FallThrough(vec![v]))
    });
    let other: ArmFn<'_, EmitCx<'c>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![native])));
    let Merged(merged) = fb.if_(cx, test, plane, Some(other))?;
    match merged[..] {
        [v] => Ok(v),
        _ => Err(cx.fail("a padded plane's sample without its merged value")),
    }
}

/// [`sampled_value`] of a sampling `s` as the device samples its image: of the null element where
/// `s` may reach a padded plane and its handle names one (a bicubic sample's answer there, as
/// Metal's is zero).
fn sampled_native(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    grads: Option<(SValue, SValue)>,
) -> BResult<SValue> {
    let padded = s.padded.is_some() || matches!(&s.op, SampleOp::Bicubic(b) if b.padded);
    let (parts, image) = sampled_parts(cx, fb, s.source, padded)?;
    let si = fb.sampled_image(parts.img, parts.sampler)?;
    if let SampleOp::QueryLevel { min } = &s.op {
        return query_level(cx, fb, si, *min);
    }
    if let SampleOp::PixelFetch { offset } = &s.op {
        let (x, at) = pixel_fetch(cx, fb, s, si, image, offset.as_ref())?;
        // A 4:2:2 texture's decoded texel where the stage decodes one (`super::chroma`).
        let x = super::chroma::sampled(cx, fb, s, image, x)?;
        // A texture held as its planes: the texel converted from both (`super::planes`).
        let x = super::planes::fetched(cx, fb, s, image, at, x)?;
        return texel_value(cx, fb, s, image, (x, None));
    }
    if let SampleOp::Bicubic(b) = &s.op {
        // The routines return the held texel, a `half` result already rounded; the word is 0.
        let x = super::bicubic::emit(cx, fb, s, si, image, b)?;
        let x = super::chroma::sampled(cx, fb, s, image, x)?;
        let x = super::planes::filtered(cx, fb, s, image, b, x)?;
        // A depth texture's sample is its first component.
        let x = if s.depth {
            fb.composite_extract(x, &[0])?
        } else {
            x
        };
        return with_word(cx, fb, &s.result, x);
    }
    let (mut coord, mut grad) = plane_and_gradients(cx, fb, s, grads)?;
    // Pixel coordinates: the plane coordinate (or its texel's centre) and any gradient over the
    // level-0 size, always or behind the runtime sampler's word. A texture slot's through a
    // runtime sampler slot, times the pair's factor, made once.
    if let (Pixel::Spec(n), Source::Combined(key)) = (s.pixel, s.source) {
        (coord, grad) = pair_scaled(cx, fb, s, (key, n), image, (coord, grad))?;
    } else if let Some(spec) = pixel_coordinates(cx, fb, s)? {
        let (size, size_lanes) = base_size(cx, fb, s, si, image)?;
        let position = centre(cx, fb, s, image)?;
        (coord, grad) = scaled(
            fb,
            s.lanes,
            (size, size_lanes),
            spec,
            position,
            (coord, grad),
        )?;
    }
    // The plane coordinate as the sample reads it (pixel coordinates scaled), whose derivatives a
    // bias past the device's limit scales.
    let plane = coord;
    let (coord, _) = layered(cx, fb, s, coord)?;
    // A sample's or gather's coordinate and operands, which a texture held as its planes samples
    // its chroma plane with or gathers its texels at (`super::planes`).
    let mut sampled = None;
    // The border's weight in it, where the function maps an extended-range texture's
    // (`super::border`).
    let mut border = None;
    let texel = match &s.op {
        SampleOp::Sample {
            lod,
            dref,
            min_lod,
            offset,
        } => {
            let (ops, dref, beyond) = sample_operands(
                cx,
                fb,
                s,
                (plane, grad, true),
                (lod, *min_lod, offset, *dref),
            )?;
            // A sample whose filter a `BGR10_XR_sRGB` texture takes from its decoded texels
            // (`super::xr_srgb`): the device samples in the arm that keeps its value alone.
            if let Some(site) = super::xr_srgb::site(cx, fb, s, image, (plane, &ops))? {
                let device: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
                    let (si, _) = sampled_image(cx, fb, s.source)?;
                    let operands = (coord, ops, dref, beyond);
                    let x = device_sample(cx, fb, s, (si, Border::Own), operands)?;
                    let border = bordered(cx, fb, (s, image), x, operands)?;
                    let x = super::chroma::sampled(cx, fb, s, image, x)?;
                    let x = super::planes::sampled(cx, fb, s, (image, parts), (coord, ops), x)?;
                    let mut values = vec![x];
                    values.extend(border);
                    Ok(ArmEnd::FallThrough(values))
                });
                let texel = super::xr_srgb::chosen(cx, fb, s, (site, coord), device)?;
                let held = held_form(cx, fb, s, image, texel)?;
                return with_word(cx, fb, &s.result, held);
            }
            sampled = Some((coord, ops));
            let operands = (coord, ops, dref, beyond);
            let x = device_sample(cx, fb, s, (si, Border::Own), operands)?;
            border = bordered(cx, fb, (s, image), x, operands)?;
            // A depth sample without comparison reads the first component.
            if s.depth && dref.is_none() {
                fb.composite_extract(x, &[0])?
            } else {
                x
            }
        }
        SampleOp::Gather {
            component,
            dref,
            offset,
        } => {
            let mut ops = ImageOperands::default();
            offset_operands(cx, fb, offset, s.lanes, &mut ops)?;
            let component = *component;
            let dref = match dref {
                Some(r) => Some(reference(cx, fb, s, *r)?),
                None => None,
            };
            match dref {
                Some(r) => fb.dref_gather(si, coord, r, &ops)?,
                None => {
                    sampled = Some((coord, ops));
                    let x = fb.gather(si, coord, component, &ops)?;
                    border =
                        super::border::weight(cx, fb, (s, image), (x, false), move |cx, fb| {
                            let si = other_border_image(cx, fb, s)?;
                            fb.gather(si, coord, component, &ops)
                        })?;
                    x
                }
            }
        }
        SampleOp::Lod { clamped, tied } => {
            // `x` is the level the sampler would access (clamped), `y` the level relative to the
            // base (unclamped).
            let l = fb.query_lod(si, coord)?;
            let level = fb.composite_extract(l, &[if *clamped { 0 } else { 1 }])?;
            return match tied {
                true => tied_to_quad(fb, level),
                false => Ok(level),
            };
        }
        SampleOp::PixelFetch { .. } | SampleOp::Bicubic(_) | SampleOp::QueryLevel { .. } => {
            return Err(cx.fail("a fetching sample or level query past its own path"))
        }
    };
    // A 4:2:2 texture's sample or gather from its decoded texels, where the stage decodes one
    // (`super::chroma`).
    let texel = super::chroma::sampled(cx, fb, s, image, texel)?;
    // A texture held as its planes: each plane's sample, converted, or Metal's gather
    // (`super::planes`).
    let texel = match sampled {
        Some(sampled) => super::planes::sampled(cx, fb, s, (image, parts), sampled, texel)?,
        None => texel,
    };
    texel_value(cx, fb, s, image, (texel, border))
}

/// Which sampler a sample goes through: its own, or the one of another border colour.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Border {
    Own,
    Other,
}

/// The sampled image sampling `s` reads, in the open block, through the sampler of another border
/// colour.
fn other_border_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<SValue> {
    let (parts, _) = sampled_parts(cx, fb, s.source, s.padded.is_some())?;
    let sampler = border_sampler(cx, fb, s.source)?;
    fb.sampled_image(parts.img, sampler)
}

/// The border's weight in the device's sample `x` of `s` with `operands` (`super::border`).
fn bordered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (s, image): (&Sampling, CombinedImage),
    x: SValue,
    operands: DeviceSample,
) -> BResult<Option<SValue>> {
    let implicit = operands.1.lod.is_none() && operands.1.grad.is_none();
    super::border::weight(cx, fb, (s, image), (x, implicit), move |cx, fb| {
        let si = other_border_image(cx, fb, s)?;
        device_sample(cx, fb, s, (si, Border::Other), operands)
    })
}

/// `level`, by arithmetic that takes the level of the whole quad where it stands (`super::query`).
fn tied_to_quad(fb: &mut FunctionBuilder<'_>, level: SValue) -> BResult<SValue> {
    let step = fb.derivative(DerivOp::DPdx, level)?;
    let step = fb.glsl(GlslOp::FAbs, &[step])?;
    let past = fb.binary(BinOp::FAdd, level, step)?;
    fb.glsl(GlslOp::NMin, &[level, past])
}

/// A sample's coordinate, operands and reference, and where its bias passes the device's limit the
/// test and the scaled derivatives that take its place.
type DeviceSample = (SValue, ImageOperands, Option<SValue>, Beyond);

/// The device's sample `s` of the sampled image `si`, which goes through the sampler `border`
/// names: past the device's bias limit the sample with the scaled derivatives replaces the implicit
/// one, which stays unconditional.
fn device_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (si, border): (SValue, Border),
    (coord, ops, dref, beyond): DeviceSample,
) -> BResult<SValue> {
    let x = fb.sample(si, coord, dref, false, &ops)?;
    let Some((test, grads)) = beyond else {
        return Ok(x);
    };
    let mut grad_ops = ops;
    grad_ops.bias = None;
    grad_ops.grad = Some(grads);
    let past: ArmFn<'_, EmitCx<'_>> = Box::new(|fb, cx| {
        // A sampled image is consumed in the block that makes it.
        let si = match border {
            Border::Own => sampled_image(cx, fb, s.source)?.0,
            Border::Other => other_border_image(cx, fb, s)?,
        };
        let x = fb.sample(si, coord, dref, false, &grad_ops)?;
        Ok(ArmEnd::FallThrough(vec![x]))
    });
    let within: ArmFn<'_, EmitCx<'_>> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![x])));
    let Merged(merged) = fb.if_(cx, test, past, Some(within))?;
    match merged[..] {
        [x] => Ok(x),
        _ => Err(cx.fail("a biased sample without its merged texel")),
    }
}

/// The plane coordinate of `s`, read from the AIR operand as given: the device's sampler, and an
/// emulation's arithmetic, read a subnormal coordinate as the device does.
pub(super) fn plane_coord(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<SValue> {
    cx.operand(fb, s.coord)
}

/// The plane coordinate of `s` and its explicit gradients, read from the AIR operands: a cube's
/// direction as given and its gradients as Metal's footprint on the face of its major axis, and a
/// rule-2 sample's the gradients `grads` its switch-at-use hoisted.
pub(super) fn plane_and_gradients(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    grads: Option<(SValue, SValue)>,
) -> BResult<(SValue, Option<(SValue, SValue)>)> {
    let coord = plane_coord(cx, fb, s)?;
    let grad = match &s.op {
        SampleOp::Sample {
            lod: Lod::Grad(dx, dy),
            ..
        } => Some((cx.operand(fb, *dx)?, cx.operand(fb, *dy)?)),
        SampleOp::Sample {
            lod: Lod::CubeGrad(dx, dy, CubeFootprint::Word),
            ..
        } => {
            let (dx, dy) = (cx.operand(fb, *dx)?, cx.operand(fb, *dy)?);
            let Some(pixel) = word_pixel(s) else {
                return Err(cx.fail("a cube footprint by a word without its sampler's word"));
            };
            let word = sampler_word(cx, fb, pixel)?;
            Some(word_footprint(fb, coord, (dx, dy), word)?)
        }
        SampleOp::Sample {
            lod: Lod::CubeGrad(dx, dy, form),
            ..
        } => {
            let (dx, dy) = (cx.operand(fb, *dx)?, cx.operand(fb, *dy)?);
            Some(cube_footprint(fb, coord, (dx, dy), *form)?)
        }
        SampleOp::Sample {
            lod: Lod::Hoisted, ..
        } => match grads {
            Some(g) => Some(g),
            None => return Err(cx.fail("a hoisted-gradient sample without its gradients")),
        },
        _ => None,
    };
    Ok((coord, grad))
}

/// The plane coordinate `coord` of `s`, a sampling of texture slot `key.texture` through runtime
/// sampler slot `n`, and its gradients `grad`, as the device's normalized sampler reads them: each
/// times the pair's factor `k`, the coordinate placed first at its texel's centre `floor(x) + 0.5`
/// where `s`'s position takes one and the slot's word states it ([`PixelPosition::TexelBySpec`]: a
/// nearest pixel sampler of one isotropic level; [`PixelPosition::Texel`], an integer texture:
/// any pixel sampler).
///
/// `k` is `1 / N` of the texture's level-0 size `N` where the slot's word states pixel
/// coordinates, else 1, and both it and the word's tests are made once per pair, in the function's
/// first block ([`EmitCx::pixel_pair`]): one size query, one division and two tests for every site
/// of the pair. A pixel sampler's coordinate is the product with the reciprocal, where it was the
/// quotient: within `PrecisionNote::PixelSamplerScaling`. At the centre the product reads the same
/// texel: its relative error, the division's and the product's rounding, is a few units of
/// `2^-24`, which moves `(i + 0.5) · k · N` by under `2^-8` of a texel on every size up to Metal's
/// largest, 16,384, against the half texel to either edge.
///
/// A normalized sampler's coordinate and gradients are each times 1: the value itself but for two
/// classes. A subnormal may come back a zero: the translation declares no 32-bit denormal mode, so
/// Vulkan lets any device's `OpFMul` flush one, as RADV's does on the RX 7900 XTX and 780M. A NaN
/// or an infinity may come back as anything: without a 32-bit `SignedZeroInfNanPreserve` Vulkan
/// lets the product assume its operands finite, as it lets an image instruction on every entry, so
/// the sample at one is the device's either way. Neither departs from documented Metal: its
/// `numeric_limits<float>` (`metal_limits`) gives `has_denorm` as indeterminate, `denorm_min()` as
/// `FLT_MIN` and no signalling NaN, and its sampler reads a subnormal normalized coordinate as a
/// zero before addressing (`PrecisionNote::DeviceSampling`), as a flushed one reads. A flush moves
/// a footprint by under `2^-111` texels on a texture of 16,384 (Metal's largest), which an `f32`
/// footprint shows only below `2^-86` texels: a level of detail below -70 with or without it, even
/// with Metal's largest `lodBias` (15.999), so both clamp to the same level and filter.
fn pair_scaled(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (key, n): (super::BindingKey, u32),
    image: CombinedImage,
    (coord, grad): (SValue, Option<(SValue, SValue)>),
) -> BResult<(SValue, Option<(SValue, SValue)>)> {
    let lanes = s.lanes;
    let pixel = pair_test(
        cx,
        fb,
        (key.texture, n),
        SamplerWord::PIXEL_COORDINATES,
        PAIR_PIXEL,
    )?;
    let size_lanes = image.plane + u8::from(image.arrayed);
    let factor = cx.pixel_pair(fb, (key.texture, n, lanes, PAIR_FACTOR), |cx, fb| {
        let (size, size_lanes) = match pushed_plane(cx, fb, key.texture, lanes)? {
            Some(size) => (size, lanes),
            None => {
                let (img, _) = identity_image(cx, fb, key)?;
                let zero = fb.u32_value(0)?;
                (fb.query(ImageQuery::SizeLod(zero), img)?, size_lanes)
            }
        };
        pair_factor(fb, pixel, size, (lanes, size_lanes))
    })?;
    let centred = match s.position {
        PixelPosition::Scaled => None,
        PixelPosition::Texel => Some(pixel),
        PixelPosition::TexelBySpec => {
            let mask = SamplerWord::nearest_pixel(image.texel != TexelClass::Float);
            Some(pair_test(cx, fb, (key.texture, n), mask, PAIR_NEAREST)?)
        }
        PixelPosition::TexelByWord => {
            return Err(cx.fail("a word's texel centre through a runtime sampler slot"))
        }
    };
    let coord = factored(fb, coord, lanes, centred, factor)?;
    let grad = match grad {
        Some((dx, dy)) => Some((
            factored(fb, dx, lanes, None, factor)?,
            factored(fb, dy, lanes, None, factor)?,
        )),
        None => None,
    };
    Ok((coord, grad))
}

/// The base level's size `s` scales or clamps its plane coordinate by, and its components: the
/// pushed one of its texture slot ([`pushed_plane`]), else image `image`'s, queried of sampled
/// image `si`, its layer count with it.
fn base_size(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    si: SValue,
    image: super::CombinedImage,
) -> BResult<(SValue, u8)> {
    let slot = match s.source {
        Source::Combined(key) => Some(key.texture),
        Source::SlotSampler { key, .. } => Some(key.texture),
        _ => None,
    };
    if let Some(slot) = slot {
        if let Some(size) = pushed_plane(cx, fb, slot, s.lanes)? {
            return Ok((size, s.lanes));
        }
    }
    let img = fb.image(si)?;
    let zero = fb.u32_value(0)?;
    let size = fb.query(ImageQuery::SizeLod(zero), img)?;
    Ok((size, image.plane + u8::from(image.arrayed)))
}

/// The pushed size of texture slot `texture`'s first level (`texture::pushed_size`) as `lanes`
/// plane components, where the function pushes it.
fn pushed_plane(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    texture: u32,
    lanes: u8,
) -> BResult<Option<SValue>> {
    let Some([width, height]) = crate::lower::texture::pushed_size(cx, fb, texture)? else {
        return Ok(None);
    };
    match lanes {
        1 => Ok(Some(width)),
        2 => {
            let u32_ = fb.uint_ty(32)?;
            let ty = fb.vec_of(u32_, 2)?;
            fb.composite_construct(ty, &[width, height]).map(Some)
        }
        _ => Err(cx.fail("a pushed size of a texture of three plane axes")),
    }
}

/// A pair's factor ([`pair_scaled`]) of `lanes` floats: `1 / N` of the level-0 size `size`
/// (`size_lanes` components, the plane's first) where `bool` `pixel` holds, else 1.
pub(super) fn pair_factor(
    fb: &mut FunctionBuilder<'_>,
    pixel: SValue,
    size: SValue,
    (lanes, size_lanes): (u8, u8),
) -> BResult<SValue> {
    let one = f32_splat(fb, 1f32.to_bits(), lanes)?;
    let inverse = scale(fb, one, size, lanes, size_lanes)?;
    fb.select(pixel, inverse, one)
}

/// `x` (`lanes` floats), placed at its texel's centre where `bool` `centred` is given and holds,
/// times `factor` ([`pair_scaled`]).
pub(super) fn factored(
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    lanes: u8,
    centred: Option<SValue>,
    factor: SValue,
) -> BResult<SValue> {
    let at = match centred {
        Some(c) => placed(fb, x, lanes, Centre::TexelWhere(c))?,
        None => x,
    };
    fb.binary(BinOp::FMul, at, factor)
}

/// The factor [`pair_scaled`] makes once per pair ([`EmitCx::pixel_pair`]), by the sites' plane
/// lanes.
const PAIR_FACTOR: u8 = 0;
/// The test of the slot's word for pixel coordinates, made once per pair.
const PAIR_PIXEL: u8 = 1;
/// The test of the slot's word for a nearest pixel sampler of one isotropic level, made once per
/// pair.
const PAIR_NEAREST: u8 = 2;

/// Part `part` of texture slot `texture`'s pair with runtime sampler slot `n`: whether the slot's
/// word masked by `mask` states a pixel sampler ([`word_states`]), tested once per pair.
fn pair_test(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    (texture, n): (u32, u32),
    mask: u32,
    part: u8,
) -> BResult<SValue> {
    cx.pixel_pair(fb, (texture, n, 0, part), |cx, fb| {
        let word = sampler_word(cx, fb, Pixel::Spec(n))?;
        word_states(fb, word, mask)
    })
}

/// Whether `s`'s plane coordinate is in pixels: `None` when normalized, `Some(None)` always, and
/// `Some(Some(c))` where `bool` `c` says so (a runtime sampler's word, its slot's pushed resource
/// ID's or its argument buffer sampler's).
pub(super) fn pixel_coordinates(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
) -> BResult<Option<Option<SValue>>> {
    Ok(match s.pixel {
        Pixel::None => None,
        Pixel::Always => Some(None),
        Pixel::Spec(_) | Pixel::Heap(_) => {
            let word = sampler_word(cx, fb, s.pixel)?;
            Some(Some(word_states(fb, word, SamplerWord::PIXEL_COORDINATES)?))
        }
    })
}

/// The word of the runtime sampler `pixel` names: a slot's pushed resource ID's high word, whole;
/// or an argument buffer's sampler's resource ID's.
pub(crate) fn sampler_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    pixel: Pixel,
) -> BResult<SValue> {
    match pixel {
        Pixel::Spec(n) => {
            let id = sampler_id(cx, fb, n)?;
            fb.composite_extract(id, &[1])
        }
        Pixel::Heap(handle) => heap_sampler_field(cx, fb, handle, SamplerField::Word),
        Pixel::None | Pixel::Always => Err(cx.fail("a constexpr sampler's word")),
    }
}

/// Under the identity domains, runtime sampler slot `n`'s resource ID (`uvec2`, the index in the
/// low word and the word in the high one), from its push field.
fn sampler_id(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, n: u32) -> BResult<SValue> {
    let slot = super::select::sampler_slot(cx.plan.stage, n);
    cx.push_field(fb, crate::pipeline::sym::PushField::SlotGuestBase(slot))
}

/// What a sampling of texture slot `texture`, with comparison or without, reads.
pub(super) fn slot_sampling(
    cx: &mut EmitCx<'_>,
    texture: u32,
    compare: bool,
) -> BResult<super::IdentitySampling> {
    let samplings = &cx.plan.families.sampler.slot_samplings;
    (samplings.get(&(texture, compare)).copied())
        .ok_or_else(|| cx.fail(format!("texture slot {texture} has no planned sampling")))
}

/// The sampler array's use a sampling of heap group `group`, with comparison or without, reads.
fn heap_use(cx: &mut EmitCx<'_>, group: u32, compare: bool) -> BResult<SamplerUse> {
    let uses = &cx.plan.families.sampler.heap_uses;
    (uses.get(&(group, compare)).copied())
        .ok_or_else(|| cx.fail(format!("heap group {group} has no planned sampling")))
}

/// Under the identity domains, the image of combined binding `key`, loaded in the open block: the
/// texture slot's element of its class's set-1 array at the index its pushed resource ID holds,
/// with the binding's identity sampling ([`super::IdentitySampling`]).
pub(super) fn identity_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    key: super::BindingKey,
) -> BResult<(SValue, super::IdentitySampling)> {
    let i = slot_sampling(cx, key.texture, key.compare)?;
    Ok((slot_image(cx, fb, key.texture, i.class)?, i))
}

/// The image texture slot `texture`'s pushed resource ID names in the set-1 array of `class`,
/// loaded in the open block.
fn slot_image(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    texture: u32,
    class: crate::pipeline::sym::ImageHandleClass,
) -> BResult<SValue> {
    let slot = (cx.plan.families.texture.slots.get(&texture)).map(|s| s.slot);
    let images = cx.decl.families.texture.heap.get(&class).copied();
    let (Some(slot), Some(images)) = (slot, images) else {
        return Err(cx.fail(format!("sampled texture slot {texture} is not declared")));
    };
    let id = cx.push_field(fb, crate::pipeline::sym::PushField::SlotGuestBase(slot))?;
    let element = fb.composite_extract(id, &[0])?;
    let base = fb.module().global_value(images)?;
    let p = fb.access_chain(base, &[element])?;
    fb.load(p, MemAccess::default())
}

/// The sampler of the sampler table entry an argument buffer's sampler handle `handle` names, in
/// set-1 sampler array `samplers`; a missed or null handle is the null entry's element 0, the
/// neutral sampler.
fn heap_sampler(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    handle: ValueId,
    samplers: GlobalId,
) -> BResult<SValue> {
    let index = heap_sampler_field(cx, fb, handle, SamplerField::Element)?;
    let base = fb.module().global_value(samplers)?;
    let p = fb.access_chain_non_uniform(base, index)?;
    fb.load(p, MemAccess::default())
}

/// The set-1 sampler array of use `use_`.
pub(crate) fn sampler_array(cx: &mut EmitCx<'_>, use_: SamplerUse) -> BResult<GlobalId> {
    match cx.decl.families.sampler.arrays.get(&use_) {
        Some(&samplers) => Ok(samplers),
        None => Err(cx.fail(format!("the sampler array of {use_:?} is not declared"))),
    }
}

/// Under the identity domains, sampler `sampler` in use `use_`: the element of the set-1 sampler
/// array of the use at the index a runtime sampler slot's pushed resource ID holds, or at a
/// constexpr sampler's pushed index (`PushField::ConstexprSampler`), uniform over the call. A
/// texture slot's sampling and a heap element's read it alike.
fn identity_sampler(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sampler: SamplerRef,
    use_: SamplerUse,
) -> BResult<SValue> {
    let samplers = sampler_array(cx, use_)?;
    let element = identity_sampler_element(cx, fb, sampler, use_)?;
    let base = fb.module().global_value(samplers)?;
    let p = fb.access_chain(base, &[element])?;
    fb.load(p, MemAccess::default())
}

/// The index of [`identity_sampler`]'s element (a `u32`).
pub(super) fn identity_sampler_element(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sampler: SamplerRef,
    use_: SamplerUse,
) -> BResult<SValue> {
    match sampler {
        SamplerRef::Slot(n) => {
            let id = sampler_id(cx, fb, n)?;
            fb.composite_extract(id, &[0])
        }
        SamplerRef::Constexpr(_) => {
            let c = CombinedSampler::new(sampler, use_.compare, use_.integer_texture);
            cx.push_field(fb, crate::pipeline::sym::PushField::ConstexprSampler(c))
        }
    }
}

/// Field `field` of the sampler table entry an argument buffer's sampler handle `handle` names: the
/// handle is the entry's index, the null entry's 0 for a missed or null id. Under the identity
/// domains the handle is the sampler's resource ID (`access::handle::identity_sampler_id`): the
/// element is its guarded index and the flags its word.
fn heap_sampler_field(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    handle: ValueId,
    field: SamplerField,
) -> BResult<SValue> {
    let id = cx.operand(fb, handle)?;
    let word = match field {
        SamplerField::Element => 0,
        SamplerField::Word => 1,
    };
    fb.composite_extract(id, &[word])
}

/// Whether sampler word `word` masked by `mask` is exactly [`SamplerWord::PIXEL_COORDINATES`] (a
/// `bool`): every predicate a sampling tests of a runtime sampler is a pixel sampler's, with the
/// other fields of `mask` at their zero values ([`SamplerWord::nearest_pixel`]).
fn word_states(fb: &mut FunctionBuilder<'_>, word: SValue, mask: u32) -> BResult<SValue> {
    let m = fb.u32_value(mask)?;
    let have = fb.binary(BinOp::BitwiseAnd, word, m)?;
    let pixel = fb.u32_value(SamplerWord::PIXEL_COORDINATES)?;
    fb.binary(BinOp::IEqual, have, pixel)
}

/// Where [`scaled`] places a pixel coordinate before its quotient: the access's
/// [`PixelPosition`], with a runtime slot's specialization or an argument
/// buffer's sampler's word test read.
#[derive(Clone, Copy, Debug)]
pub(super) enum Centre {
    /// The coordinate as given.
    None,
    /// Its texel's centre, `floor(x) + 0.5`.
    Texel,
    /// The centre of the texel a dynamic offset (as floats, one a plane lane) moves its texel to
    /// ([`Offset::Centred`]), `floor(x) + offset + 0.5`.
    Moved(SValue),
    /// Its texel's centre where `bool` `c` holds, else the coordinate as given.
    TexelWhere(SValue),
}

/// The [`Centre`] of sampling `s` of `image`: through a runtime sampler slot or an argument
/// buffer's sampler its texel's centre where its word states a nearest pixel sampler of one
/// isotropic level (`SamplerWord::nearest_pixel`; any filter of an integer texture).
pub(super) fn centre(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: CombinedImage,
) -> BResult<Centre> {
    Ok(match s.position {
        PixelPosition::Scaled => Centre::None,
        PixelPosition::Texel => match &s.op {
            SampleOp::Sample {
                offset: Some(Offset::Centred(v)),
                ..
            } => {
                let o = metal_offset(cx, fb, *v, s.lanes)?;
                let f = fb.f32_ty()?;
                let ty = fb.vec_of(f, s.lanes)?;
                Centre::Moved(fb.convert(ConvOp::ConvertSToF, o, ty)?)
            }
            _ => Centre::Texel,
        },
        PixelPosition::TexelBySpec => {
            let Pixel::Spec(_) = s.pixel else {
                return Err(cx.fail("a specialized texel centre without a runtime sampler slot"));
            };
            // The slot's word says whether it is a nearest pixel sampler, as an argument buffer's
            // sampler's does.
            let mask = SamplerWord::nearest_pixel(image.texel != TexelClass::Float);
            let word = sampler_word(cx, fb, s.pixel)?;
            Centre::TexelWhere(word_states(fb, word, mask)?)
        }
        PixelPosition::TexelByWord => {
            let Pixel::Heap(handle) = s.pixel else {
                return Err(cx.fail("a word's texel centre without an argument buffer's sampler"));
            };
            let mask = SamplerWord::nearest_pixel(image.texel != TexelClass::Float);
            let word = heap_sampler_field(cx, fb, handle, SamplerField::Word)?;
            Centre::TexelWhere(word_states(fb, word, mask)?)
        }
    })
}

/// The `lanes`-float splat of the `f32` of bits `bits`.
fn f32_splat(fb: &mut FunctionBuilder<'_>, bits: u32, lanes: u8) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let c = fb.module().scalar_const(f, u64::from(bits))?;
    let c = match lanes {
        1 => c,
        n => {
            let ty = fb.vec_of(f, n)?;
            fb.module().constant(Constant::Composite {
                ty,
                parts: vec![c; usize::from(n)].into(),
            })?
        }
    };
    fb.module().const_value(c)
}

/// The plane coordinate `x` (`lanes` floats) placed at `centre`: `floor(x) + 0.5` is exact wherever
/// a texel can be, below `2^23`, and so is a moved one below `2^22`.
fn placed(fb: &mut FunctionBuilder<'_>, x: SValue, lanes: u8, centre: Centre) -> BResult<SValue> {
    let half = |fb: &mut FunctionBuilder<'_>| f32_splat(fb, 0.5f32.to_bits(), lanes);
    match centre {
        Centre::None => Ok(x),
        Centre::Texel => {
            let floor = fb.glsl(GlslOp::Floor, &[x])?;
            let h = half(fb)?;
            fb.binary(BinOp::FAdd, floor, h)
        }
        Centre::Moved(offset) => {
            let floor = fb.glsl(GlslOp::Floor, &[x])?;
            let texel = fb.binary(BinOp::FAdd, floor, offset)?;
            let h = half(fb)?;
            fb.binary(BinOp::FAdd, texel, h)
        }
        Centre::TexelWhere(c) => {
            let at = placed(fb, x, lanes, Centre::Texel)?;
            fb.select(c, at, x)
        }
    }
}

/// The plane coordinate `coord` (`lanes` floats) placed at `centre`, and gradients `grad`, over
/// the level-0 size `size` (`size_lanes` components): always, or where `spec` holds.
pub(super) fn scaled(
    fb: &mut FunctionBuilder<'_>,
    lanes: u8,
    (size, size_lanes): (SValue, u8),
    spec: Option<SValue>,
    centre: Centre,
    (coord, grad): (SValue, Option<(SValue, SValue)>),
) -> BResult<(SValue, Option<(SValue, SValue)>)> {
    let pick = |fb: &mut FunctionBuilder<'_>, x: SValue, at: SValue| -> BResult<SValue> {
        let scaled = scale(fb, at, size, lanes, size_lanes)?;
        match spec {
            Some(c) => fb.select(c, scaled, x),
            None => Ok(scaled),
        }
    };
    let at = placed(fb, coord, lanes, centre)?;
    let coord = pick(fb, coord, at)?;
    let grad = match grad {
        Some((dx, dy)) => Some((pick(fb, dx, dx)?, pick(fb, dy, dy)?)),
        None => None,
    };
    Ok((coord, grad))
}

/// The coordinate `coord` of `s` with the array layer as its last component, as a float, and
/// the layer.
pub(super) fn layered(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    coord: SValue,
) -> BResult<(SValue, Option<SValue>)> {
    let layer = match s.layer {
        Some(l) => Some(cx.operand(fb, l)?),
        None => None,
    };
    let Some(l) = layer else {
        return Ok((coord, None));
    };
    let f = fb.f32_ty()?;
    let lf = fb.convert(ConvOp::ConvertUToF, l, f)?;
    let ty = fb.vec_of(f, s.lanes + 1)?;
    Ok((fb.composite_construct(ty, &[coord, lf])?, layer))
}

/// The texel offset operand of `o` on a `lanes`-component plane: a constant's `ConstOffset`, a
/// dynamic one's `Offset` as Metal reads it, which an armed offset arms
/// (`FunctionBuilder::arm_offset`, [`arm_selector`]): every access it is the operand of becomes
/// the switch over its values. An offset that moves the texel's centre is in the coordinate
/// already ([`Centre::Moved`]) and has none.
pub(super) fn offset_operands(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    o: &Option<Offset>,
    lanes: u8,
    ops: &mut ImageOperands,
) -> BResult<()> {
    match o {
        Some(Offset::Const(k)) => ops.const_offset = Some(const_offset(fb, k)?),
        Some(Offset::Dynamic(v, arms)) => {
            let value = metal_offset(cx, fb, *v, lanes)?;
            if let Some(a) = arms {
                let selector = arm_selector(fb, value, a, lanes)?;
                fb.arm_offset(
                    value,
                    ArmedOffset {
                        selector,
                        lanes: a.lanes.clone(),
                    },
                )?;
            }
            ops.offset = Some(value);
        }
        Some(Offset::Centred(_)) | None => {}
    }
    Ok(())
}

/// The selector of armed offset `arms` whose value Metal reads is `value` (`lanes` signed lanes,
/// each in `[-8, 7]`): a `u32` whose bits `4j .. 4j + 4` hold the `j`-th dynamic lane plus 8.
fn arm_selector(
    fb: &mut FunctionBuilder<'_>,
    value: SValue,
    arms: &super::OffsetArms,
    lanes: u8,
) -> BResult<SValue> {
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let u32_ = fb.uint_ty(32)?;
    let eight = fb.scalar_value(i32_, 8)?;
    let mut selector = None;
    let dynamic =
        (0..u32::from(lanes)).filter(|k| arms.lanes.get(*k as usize).is_some_and(Option::is_none));
    for (j, k) in dynamic.enumerate() {
        let x = if lanes == 1 {
            value
        } else {
            fb.composite_extract(value, &[k])?
        };
        let x = fb.binary(BinOp::IAdd, x, eight)?;
        let x = fb.convert(ConvOp::Bitcast, x, u32_)?;
        let x = match j {
            0 => x,
            _ => {
                let shift = fb.u32_value(4 * j as u32)?;
                fb.binary(BinOp::ShiftLeftLogical, x, shift)?
            }
        };
        selector = Some(match selector {
            None => x,
            Some(s) => fb.binary(BinOp::BitwiseOr, s, x)?,
        });
    }
    selector.ok_or(BuildError::Operand {
        op: crate::spv::Op::Switch,
        rule: OperandRule::Arity,
    })
}

/// A dynamic bias's test of the device's limit and the scaled derivatives a sample takes where
/// it passes.
pub(super) type Beyond = Option<(SValue, (SValue, SValue))>;

/// The operands of sample `s` (level `lod`, `min_lod` clamp, `offset`, comparison `dref`) at
/// plane coordinate `plane` with gradients `grad`: its image operands, its comparison reference,
/// and for a bias decided per invocation the test and the gradients that replace the `Bias`
/// operand where it holds, both in the implicit sample's own position. An `unshared`
/// sample's axis gradients read its texture's level-0 size and its sampler's word; a shared one (a
/// switch-at-use's emulation, whose arms' samplers differ) takes the derivatives scaled by `2^B`
/// through every sampler, the isotropic route.
pub(super) fn sample_operands(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    (plane, grad, unshared): (SValue, Option<(SValue, SValue)>, bool),
    (lod, min_lod, offset, dref): (&Lod, Option<ValueId>, &Option<Offset>, Option<ValueId>),
) -> BResult<(ImageOperands, Option<SValue>, Beyond)> {
    let mut ops = ImageOperands::default();
    let mut beyond = None;
    match lod {
        Lod::Implicit { bias, reach } => {
            if let Some(b) = bias {
                let b = cx.operand(fb, *b)?;
                // Metal's reading of the bias, but where the device's sampler reads it.
                let b = match reach {
                    BiasReach::Metal => b,
                    _ => metal_bias(fb, b)?,
                };
                // The level-0 size the axis gradients read, where they are taken.
                let axes = match reach {
                    BiasReach::Axes if unshared => {
                        // A sampled image is consumed in the block that makes it.
                        let (si, image) = sampled_image(cx, fb, s.source)?;
                        let img = fb.image(si)?;
                        let zero = fb.u32_value(0)?;
                        let size = fb.query(ImageQuery::SizeLod(zero), img)?;
                        Some((size, image.plane + u8::from(image.arrayed)))
                    }
                    _ => None,
                };
                match *reach {
                    BiasReach::Metal | BiasReach::Within => ops.bias = Some(b),
                    BiasReach::Beyond => {
                        ops.grad = Some(plane_bias_gradients(fb, plane, b, s.lanes)?);
                    }
                    BiasReach::Axes => {
                        ops.grad = Some(match axes {
                            Some(size) => plane_axis_gradients(fb, plane, b, size)?,
                            None => plane_bias_gradients(fb, plane, b, s.lanes)?,
                        });
                    }
                    BiasReach::Either {
                        max_bias_bits,
                        sampler_bias_bits,
                    } => {
                        // The derivatives in the implicit sample's own position, before any
                        // branch: both need the fragment's uniform control flow.
                        let scaled = plane_bias_gradients(fb, plane, b, s.lanes)?;
                        let past = past_limit(fb, b, max_bias_bits, sampler_bias_bits)?;
                        ops.bias = Some(b);
                        beyond = Some((past, scaled));
                    }
                }
            }
        }
        Lod::Level(Some(l)) => ops.lod = Some(cx.operand(fb, *l)?),
        Lod::Level(None) => ops.lod = Some(fb.f32_value(f32::from_bits(0))?),
        Lod::Base { bias, min } => ops.lod = Some(base_level(cx, fb, *bias, *min)?),
        Lod::Grad(..) | Lod::CubeGrad(..) | Lod::Hoisted => ops.grad = grad,
    }
    if let Some(m) = min_lod {
        ops.min_lod = Some(cx.operand(fb, m)?);
    }
    // An armed offset's switch holds no implicit level: the sample takes the gradients its bias
    // takes past the device's limit (the derivatives scaled by `2^B`, or the axis gradients
    // through an anisotropic word), or the plain derivatives without a bias, all in its own
    // position (`PrecisionNote::GradFromBias`).
    if matches!(offset, Some(Offset::Dynamic(_, Some(_))))
        && ops.lod.is_none()
        && ops.grad.is_none()
    {
        let grads = match (beyond.take(), ops.bias.take(), lod) {
            (Some((_, grads)), _, _) => grads,
            (
                None,
                Some(b),
                Lod::Implicit {
                    reach: BiasReach::Metal,
                    ..
                },
            ) => {
                let b = metal_bias(fb, b)?;
                plane_bias_gradients(fb, plane, b, s.lanes)?
            }
            (None, Some(b), _) => plane_bias_gradients(fb, plane, b, s.lanes)?,
            (None, None, _) => (
                fb.derivative(DerivOp::DPdx, plane)?,
                fb.derivative(DerivOp::DPdy, plane)?,
            ),
        };
        ops.grad = Some(grads);
    }
    offset_operands(cx, fb, offset, s.lanes, &mut ops)?;
    let dref = match dref {
        Some(r) => Some(reference(cx, fb, s, r)?),
        None => None,
    };
    Ok((ops, dref, beyond))
}

/// The reference `r` of sampling `s`'s depth comparison as the comparison reads it: clamped to
/// `[0, 1]`, a NaN taken as 0, where the pipeline's `fragmentDepthCompareClampMask` clamps it
/// ([`Sampling::clamp_reference`]), else as computed.
pub(super) fn reference(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    r: ValueId,
) -> BResult<SValue> {
    let r = cx.operand(fb, r)?;
    if !s.clamp_reference {
        return Ok(r);
    }
    let zero = fb.f32_value(f32::from_bits(0))?;
    let one = fb.f32_value(f32::from_bits(1.0f32.to_bits()))?;
    let is_nan = fb.unary(UnOp::IsNan, r)?;
    let r = fb.select(is_nan, zero, r)?;
    fb.glsl(GlslOp::NClamp, &[r, zero, one])
}

/// The derivatives of 2D plane coordinate `plane` in the open block as the axis gradients of
/// Metal's bias `bias` on a texture of level-0 size `size` ([`axis_gradients`]).
pub(super) fn plane_axis_gradients(
    fb: &mut FunctionBuilder<'_>,
    plane: SValue,
    bias: SValue,
    (size, size_lanes): (SValue, u8),
) -> BResult<(SValue, SValue)> {
    let dx = fb.derivative(DerivOp::DPdx, plane)?;
    let dy = fb.derivative(DerivOp::DPdy, plane)?;
    axis_gradients(fb, (dx, dy), bias, size, size_lanes)
}

/// The derivatives of plane coordinate `plane` (`lanes` floats) in the open block, scaled by
/// `2^bias` ([`bias_gradients`]).
fn plane_bias_gradients(
    fb: &mut FunctionBuilder<'_>,
    plane: SValue,
    bias: SValue,
    lanes: u8,
) -> BResult<(SValue, SValue)> {
    let dx = fb.derivative(DerivOp::DPdx, plane)?;
    let dy = fb.derivative(DerivOp::DPdy, plane)?;
    bias_gradients(fb, dx, dy, bias, lanes)
}

/// Whether bias `b`, with the sampler's own bias (`f32` bits), passes the device's
/// `maxSamplerLodBias` (`f32` bits), where Vulkan clamps the sum: `|b + own| > max`, false for a
/// NaN sum (which keeps the `Bias` operand).
fn past_limit(
    fb: &mut FunctionBuilder<'_>,
    b: SValue,
    max_bias_bits: u32,
    sampler_bias_bits: u32,
) -> BResult<SValue> {
    let sum = if sampler_bias_bits & 0x7fff_ffff == 0 {
        b
    } else {
        let own = fb.f32_value(f32::from_bits(sampler_bias_bits))?;
        fb.binary(BinOp::FAdd, b, own)?
    };
    let magnitude = fb.glsl(GlslOp::FAbs, &[sum])?;
    let max = fb.f32_value(f32::from_bits(max_bias_bits))?;
    fb.binary(BinOp::FOrdGreaterThan, magnitude, max)
}

/// A dynamic texel offset of `lanes` components as Metal reads it: each signed component's low
/// [`super::METAL_TEXEL_OFFSET_BITS`] bits sign-extended (`OpBitFieldSExtract(v, 0, 4)`,
/// [`super::metal_offset`]). The value always lies in Metal's range [`super::METAL_TEXEL_OFFSET`],
/// so as the `Offset` operand it lies in the device's range, which selection checked contains
/// Metal's (VUID-RuntimeSpirv-OpImageSample-06435/06436, OpImage-06376/06377); a pixel fetch adds
/// it to the texel coordinate.
pub(super) fn metal_offset(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: ValueId,
    lanes: u8,
) -> BResult<SValue> {
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let ivec = fb.vec_of(i32_, lanes)?;
    let v = cx.operand(fb, v)?;
    // The operand is a signed vector; a lowered `i32` lane may be held unsigned.
    let v = if fb.value_ty(v)? == ivec {
        v
    } else {
        fb.convert(ConvOp::Bitcast, v, ivec)?
    };
    let zero = fb.u32_value(0)?;
    let bits = fb.u32_value(super::METAL_TEXEL_OFFSET_BITS)?;
    fb.bit_field_extract(true, v, zero, bits)
}

/// Metal's answer to a LOD query outside a fragment function: 0 for the unclamped level (`min`
/// `None`), and for the clamped one the sampler's minimum level in sixty-fourths bounded by the
/// last level of `si`'s image; a runtime sampler's from its word ([`MinLevel::Slot`],
/// [`word_min_level`]).
fn query_level(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    si: SValue,
    min: Option<MinLevel>,
) -> BResult<SValue> {
    let min = match min {
        None | Some(MinLevel::Const(0)) => return fb.f32_value(f32::from_bits(0)),
        Some(MinLevel::Const(v)) => fb.f32_value(f32::from_bits((v as f32 / 64.0).to_bits()))?,
        Some(MinLevel::Slot(n)) => {
            let word = sampler_word(cx, fb, Pixel::Spec(n))?;
            word_min_level(fb, word)?
        }
    };
    let img = fb.image(si)?;
    let levels = fb.query(ImageQuery::Levels, img)?;
    let one = fb.u32_value(1)?;
    let last = fb.binary(BinOp::ISub, levels, one)?;
    let f = fb.f32_ty()?;
    let last = fb.convert(ConvOp::ConvertUToF, last, f)?;
    fb.glsl(GlslOp::FMin, &[min, last])
}

/// The level (an `f32`) a clamped LOD query outside a fragment function answers through the
/// runtime sampler of word `word` (a `u32`) before the texture's last level bounds it: 0 where the
/// word states no mip filter, else the level a nearest mip filter reads at its `lodMinClamp`
/// (`SamplerWord::LEVEL_MIN`). The word holds no finer level, so under a linear mip filter with a
/// clamp between whole levels this is not the clamp Metal was measured to answer
/// (`metal::sampler::query_min_level`); MSL leaves the query undefined outside a fragment function
/// (MSL 6.13).
fn word_min_level(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
    let u32_const = |fb: &mut FunctionBuilder<'_>, v: u32| -> BResult<SValue> { fb.u32_value(v) };
    let shift = u32_const(fb, SamplerWord::LEVEL_MIN_SHIFT)?;
    let level = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let mask = u32_const(fb, SamplerWord::LEVEL_MIN >> SamplerWord::LEVEL_MIN_SHIFT)?;
    let level = fb.binary(BinOp::BitwiseAnd, level, mask)?;
    let mip = u32_const(fb, SamplerWord::MIP_FILTER)?;
    let mip = fb.binary(BinOp::BitwiseAnd, word, mip)?;
    let zero = u32_const(fb, 0)?;
    let none = fb.binary(BinOp::IEqual, mip, zero)?;
    let level = fb.select(none, zero, level)?;
    let f = fb.f32_ty()?;
    fb.convert(ConvOp::ConvertUToF, level, f)
}

/// Metal's length of the gradient of components `x` and `y` (`f32`s): `max(M + 3m/16, 49M/64 +
/// 21m/32)` of their larger and smaller magnitude `M` and `m`, each product and sum rounded as
/// written (no contraction). Measured on an Apple M4 under macOS 27.0.1, 2D textures sampled with
/// gradients through anisotropic samplers.
fn metal_length(fb: &mut FunctionBuilder<'_>, x: SValue, y: SValue) -> BResult<SValue> {
    let x = fb.glsl(GlslOp::FAbs, &[x])?;
    let y = fb.glsl(GlslOp::FAbs, &[y])?;
    let big = fb.glsl(GlslOp::FMax, &[x, y])?;
    let small = fb.glsl(GlslOp::FMin, &[x, y])?;
    let term = |fb: &mut FunctionBuilder<'_>, p: f32, q: f32| -> BResult<SValue> {
        let pc = fb.f32_value(f32::from_bits(p.to_bits()))?;
        let qc = fb.f32_value(f32::from_bits(q.to_bits()))?;
        let a = fb.binary_with(BinOp::FMul, big, pc, Contraction::Forbidden)?;
        let b = fb.binary_with(BinOp::FMul, small, qc, Contraction::Forbidden)?;
        fb.binary_with(BinOp::FAdd, a, b, Contraction::Forbidden)
    };
    let first = term(fb, 1.0, 0.1875)?;
    let second = term(fb, 0.765_625, 0.656_25)?;
    fb.glsl(GlslOp::FMax, &[first, second])
}

/// The explicit level of a sample outside a fragment function (`Lod::Base`): Metal's default level
/// 0 shifted by the whole bias (Metal does not clamp it to `maxSamplerLodBias`, and an explicit
/// level is not clamped there either), then bounded below by the minimum-LOD clamp.
pub(super) fn base_level(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    bias: Option<ValueId>,
    min: Option<ValueId>,
) -> BResult<SValue> {
    let mut level = match bias {
        Some(b) => cx.operand(fb, b)?,
        None => fb.f32_value(f32::from_bits(0))?,
    };
    if let Some(m) = min {
        let m = cx.operand(fb, m)?;
        level = fb.glsl(GlslOp::FMax, &[level, m])?;
    }
    Ok(level)
}

/// Where the word of sample `s`'s runtime or argument buffer's sampler is read: its pixel
/// handling's, else (a cube's) its source's sampler slot or sampler table entry.
pub(super) fn word_pixel(s: &Sampling) -> Option<Pixel> {
    match (s.pixel, s.source) {
        (Pixel::Spec(_) | Pixel::Heap(_), _) => Some(s.pixel),
        (
            _,
            Source::Combined(super::BindingKey {
                sampler: SamplerRef::Slot(n),
                ..
            })
            | Source::Heap {
                key:
                    super::HeapKey {
                        sampler: SamplerRef::Slot(n),
                        ..
                    },
                ..
            },
        ) => Some(Pixel::Spec(n)),
        (_, Source::HeapSampler { sampler, .. } | Source::SlotSampler { sampler, .. }) => {
            Some(Pixel::Heap(sampler))
        }
        _ => None,
    }
}

/// The texel a nearest, clamp-to-edge pixel sampler returns, exactly: `OpImageFetch` of the base
/// level at `clamp(floor(coord) + offset, 0, size - 1)`, the layer clamped into the array as
/// sampling clamps it. A depth texel is its first component. With the coordinate it fetched at.
fn pixel_fetch(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    si: SValue,
    image: super::CombinedImage,
    offset: Option<&Offset>,
) -> BResult<(SValue, SValue)> {
    let img = fb.image(si)?;
    let zero = fb.u32_value(0)?;
    // An array's layer count is asked of the image, and its size with it.
    let (size, size_lanes) = match s.layer {
        Some(_) => {
            let size = fb.query(ImageQuery::SizeLod(zero), img)?;
            (size, image.plane + u8::from(image.arrayed))
        }
        None => base_size(cx, fb, s, si, image)?,
    };
    let u32_ = fb.uint_ty(32)?;
    let i32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let lanes = s.lanes;
    let ivec = fb.vec_of(i32_, lanes)?;
    let uvec = fb.vec_of(u32_, lanes)?;
    // The plane components of the size, and of the constant 1.
    let plane = match (lanes, size_lanes) {
        (l, n) if l == n => size,
        (1, _) => fb.composite_extract(size, &[0])?,
        (l, _) => {
            let idx: Vec<u32> = (0..u32::from(l)).collect();
            fb.vector_shuffle(size, size, &idx)?
        }
    };
    let one = |fb: &mut FunctionBuilder<'_>, ty: crate::spirv::ids::TypeId, n: u8| {
        let c = fb.module().scalar_const(ty, 1)?;
        let c = if n == 1 {
            c
        } else {
            let vt = fb.vec_of(ty, n)?;
            fb.module().constant(Constant::Composite {
                ty: vt,
                parts: vec![c; usize::from(n)].into(),
            })?
        };
        fb.module().const_value(c)
    };
    let coord = plane_coord(cx, fb, s)?;
    let floor = fb.glsl(GlslOp::Floor, &[coord])?;
    let mut texel = fb.convert(ConvOp::ConvertFToS, floor, ivec)?;
    match offset {
        Some(Offset::Const(k)) => {
            let k = const_offset(fb, k)?;
            texel = fb.binary(BinOp::IAdd, texel, k)?;
        }
        Some(Offset::Dynamic(v, _) | Offset::Centred(v)) => {
            let v = metal_offset(cx, fb, *v, lanes)?;
            texel = fb.binary(BinOp::IAdd, texel, v)?;
        }
        None => {}
    }
    // Clamp to edge: into `[0, size - 1]` per axis (a level-0 size is at least 1).
    let one_u = one(fb, u32_, lanes)?;
    let top = fb.binary(BinOp::ISub, plane, one_u)?;
    let top = fb.convert(ConvOp::Bitcast, top, ivec)?;
    let lo = fb.module().constant(Constant::Null { ty: ivec })?;
    let lo = fb.module().const_value(lo)?;
    let texel = fb.glsl(GlslOp::SClamp, &[texel, lo, top])?;
    let texel = fb.convert(ConvOp::Bitcast, texel, uvec)?;
    // The layer, which sampling clamps into the array.
    let layer = match s.layer {
        Some(l) => {
            let l = cx.operand(fb, l)?;
            let layers = fb.composite_extract(size, &[u32::from(lanes)])?;
            let one = one(fb, u32_, 1)?;
            let last = fb.binary(BinOp::ISub, layers, one)?;
            Some(fb.glsl(GlslOp::UMin, &[l, last])?)
        }
        None => None,
    };
    let at = match layer {
        Some(l) => {
            let ty = fb.vec_of(u32_, lanes + 1)?;
            fb.composite_construct(ty, &[texel, l])?
        }
        None => texel,
    };
    let ops = ImageOperands {
        lod: Some(zero),
        ..ImageOperands::default()
    };
    let x = fb.fetch(img, at, &ops)?;
    let x = match s.depth {
        true => fb.composite_extract(x, &[0])?,
        false => x,
    };
    Ok((x, at))
}

/// The sampling result of image texel `texel`, with the border's weight in it where the function
/// maps one (`super::border`): the held texel ([`held_value`]), as `{T, i8}`
/// where the result is one, with status word 0, Metal's for a resident access.
pub(super) fn texel_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: super::CombinedImage,
    texel: (SValue, Option<SValue>),
) -> BResult<SValue> {
    let held = held_value(cx, fb, s, image, texel)?;
    with_word(cx, fb, &s.result, held)
}

/// The held texel of sampling `s`'s image texel `texel`: an 8-bit sRGB texel's raw code decoded
/// by the device's transfer, else the texel held as the result's type holds it.
pub(super) fn held_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: super::CombinedImage,
    texel: (SValue, Option<SValue>),
) -> BResult<SValue> {
    let texel = extended_value(cx, fb, s, image, texel)?;
    held_form(cx, fb, s, image, texel)
}

/// Metal's value `texel` of sampling `s` as the result's type holds it.
fn held_form(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: super::CombinedImage,
    texel: SValue,
) -> BResult<SValue> {
    let Some(form) = s.texel else {
        return Err(cx.fail("a sample without a texel form"));
    };
    held_texel(fb, image.texel, form, texel)
}

/// The device's value `texel` of sampling `s` of a `float` colour texture, as Metal reads it where
/// the texture's word names an extended-range format held as UNORM codes
/// (`lower::texture::extended_unorm`): a sample's filter, and a fetch's texel and a gather's
/// texels by their codes, `border` the border's weight in it (`super::border`). A depth texture's,
/// a comparison's and another class's are `texel`.
pub(super) fn extended_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    s: &Sampling,
    image: super::CombinedImage,
    (texel, border): (SValue, Option<SValue>),
) -> BResult<SValue> {
    use crate::lower::texture::extended_unorm::{self as xr, Lanes, Word};
    if image.texel != TexelClass::Float || s.depth {
        return Ok(texel);
    }
    let (lanes, source) = match &s.op {
        SampleOp::Sample { dref: None, .. } => (Lanes::Texel, xr::Source::Filtered),
        SampleOp::PixelFetch { .. } => (Lanes::Texel, xr::Source::Texel),
        SampleOp::Gather {
            component,
            dref: None,
            ..
        } => (Lanes::Gather(*component), xr::Source::Texel),
        _ => return Ok(texel),
    };
    let word = match s.source {
        Source::Combined(key) => Word::Slot(key.texture),
        Source::SlotSampler { key, .. } => Word::Slot(key.texture),
        Source::Heap { handle, .. }
        | Source::HeapSampler { handle, .. }
        | Source::HeapArray { handle, .. } => {
            Word::Heap(crate::lower::access::handle::heap_value(cx, fb, handle)?)
        }
    };
    let x = xr::Coded { x: texel, border };
    xr::decoded(cx, fb, word, x, (lanes, source), s.half(), None)
}

#[cfg(test)]
mod axis_tests;

#[cfg(test)]
mod centre_tests;

#[cfg(test)]
mod tests {
    use super::{metal_bias_of, BIAS_EXPONENT_MAX, BIAS_EXPONENT_MIN};

    /// `Frexp`'s exponent of finite `x`: `x = m · 2^e` with `|m|` in `[1/2, 1)`; 0 for zero.
    fn frexp_exponent(x: f32) -> i32 {
        if x == 0.0 {
            return 0;
        }
        let bits = x.abs().to_bits();
        let biased = (bits >> 23) as i32;
        if biased == 0 {
            // A denormal: its exponent from the leading one of the mantissa.
            -126 - ((bits << 9).leading_zeros() as i32)
        } else {
            biased - 126
        }
    }

    /// `x · 2^e`, rounded once to `f32` (`Ldexp`).
    fn ldexp(x: f32, e: i32) -> f32 {
        (f64::from(x) * 2f64.powi(e)) as f32
    }

    /// `bias_gradients` on the CPU, with `Exp2` exact (rounded once to `f32`): the model of the
    /// emitted sequence, step for step.
    fn scaled(dx: [f32; 2], dy: [f32; 2], bias: f32) -> ([f32; 2], [f32; 2]) {
        let largest = dx.iter().chain(&dy).map(|x| x.abs()).fold(0.0f32, f32::max);
        let e = frexp_exponent(largest);
        let t = (bias + e as f32).clamp(BIAS_EXPONENT_MIN, BIAS_EXPONENT_MAX);
        let s = 2f64.powf(f64::from(t)) as f32;
        let m = |d: [f32; 2]| [ldexp(d[0], -e) * s, ldexp(d[1], -e) * s];
        (m(dx), m(dy))
    }

    /// The level of a scaled pair on a 16-texel plane (the larger gradient length, in texels).
    fn level(dx: [f32; 2], dy: [f32; 2]) -> f64 {
        let len = |d: [f32; 2]| (f64::from(d[0]).powi(2) + f64::from(d[1]).powi(2)).sqrt();
        (len(dx).max(len(dy)) * 16.0).log2()
    }

    /// The scaled derivatives are finite for every bias, never `0 · ∞` = NaN in a zero component,
    /// and give the level Metal's whole bias gives: the derivatives' level plus the bias wherever
    /// that is in range, at least 125 (past any texture's top level) wherever it is at least 125,
    /// and below 0 (magnified) wherever it is far below 0. An integer bias in range only moves
    /// exponents, so its pair is exactly the derivatives times `2^bias`; a zero pair stays zero
    /// (magnified).
    #[test]
    fn bias_gradients_are_finite_and_saturate_as_the_whole_bias() {
        // `a2_fragment_bias_clamp`'s 2^13 normalized units per pixel (level 17), an ordinary one,
        // and a denormal one.
        let derivatives = [8192.0f32, 0.75, 2f32.powi(-140)];
        let biases = [
            -17.5f32,
            -17.0,
            3.0,
            99.5,
            126.0,
            200.0,
            1000.0,
            f32::MAX,
            -100.0,
            -1000.0,
            f32::MIN,
        ];
        for d in derivatives {
            for bias in biases {
                let (x, y) = scaled([d, 0.0], [0.0, d], bias);
                assert!(
                    x.iter().chain(&y).all(|v| v.is_finite()),
                    "{d} {bias}: {x:?} {y:?}"
                );
                assert_eq!((x[1], y[0]), (0.0, 0.0), "{d} {bias}: a zero stays zero");
                let exact = (f64::from(d) * 16.0).log2() + f64::from(bias);
                let got = level(x, y);
                if exact >= 125.0 {
                    assert!(got >= 125.0, "{d} {bias}: {got} for {exact}");
                } else if exact < -100.0 {
                    assert!(got < 0.0, "{d} {bias}: {got} for {exact}");
                } else {
                    assert!((got - exact).abs() < 1e-3, "{d} {bias}: {got} for {exact}");
                }
                if bias.fract() == 0.0 && exact.abs() < 100.0 {
                    let times = |v: f32| (f64::from(v) * 2f64.powf(f64::from(bias))) as f32;
                    assert_eq!((x[0], y[1]), (times(d), times(d)), "{d} {bias}: exact");
                }
            }
        }
        assert_eq!(scaled([0.0; 2], [0.0; 2], 1000.0), ([0.0; 2], [0.0; 2]));
    }

    /// Every finite non-negative `half`, as `f32`, in increasing order (its bits' order): decoded
    /// from the bits alone, a reference independent of the rounding under test.
    fn halves() -> Vec<f32> {
        (0u32..0x7c00)
            .map(|bits| {
                let (e, m) = ((bits >> 10) as i32, f64::from(bits & 0x3ff));
                let x = if e == 0 {
                    m * 2f64.powi(-24)
                } else {
                    (1.0 + m / 1024.0) * 2f64.powi(e - 15)
                };
                x as f32
            })
            .collect()
    }

    /// `x` (finite, at most 65504 in magnitude) rounded to the nearest `half`, ties to the even
    /// one, by search in `table` ([`halves`]).
    fn to_half(table: &[f32], x: f32) -> f32 {
        let a = x.abs();
        let i = table.partition_point(|h| *h < a);
        let h = match (table.get(i.wrapping_sub(1)), table.get(i)) {
            (_, Some(&hi)) if hi == a => hi,
            (Some(&lo), Some(&hi)) => {
                let (dl, dh) = (f64::from(a) - f64::from(lo), f64::from(hi) - f64::from(a));
                if dl < dh || (dl == dh && (i - 1) % 2 == 0) {
                    lo
                } else {
                    hi
                }
            }
            (None, Some(&hi)) => hi,
            (Some(&lo), None) => lo,
            (None, None) => unreachable!("an empty table"),
        };
        h.copysign(x)
    }

    /// Metal's reading of bias `b`, by [`to_half`]: the rule as measured.
    fn reference(table: &[f32], b: f32) -> f32 {
        let h = to_half(table, b.clamp(-64.0, 64.0));
        ((h * 64.0).floor() / 64.0).clamp(-32.0, 31.984375)
    }

    /// The module's reading of a bias (`metal_bias_of`, which `metal_bias` emits step for step) is
    /// Metal's measured rule, `half` rounding to nearest even, the floor at `1/64` and the clamp,
    /// at every `half` and the neighbours and midpoints of every one up to 64 (each rounding's tie
    /// and its two sides), at every `f32` bias within `±2^-12` of a multiple of `1/64` in `[-40,
    /// 40]` sampled by a stride, and at the ends: a NaN stays a NaN, and a bias past Metal's range
    /// reads its end.
    #[test]
    fn a_bias_reads_as_metals_fixed_point_reading() {
        let table = halves();
        let mut points: Vec<f32> = Vec::new();
        for (i, &h) in table.iter().enumerate().filter(|(_, h)| **h <= 64.0) {
            points.push(h);
            if let Some(&next) = table.get(i + 1) {
                let mid = ((f64::from(h) + f64::from(next)) / 2.0) as f32;
                points.extend([mid, f32::from_bits(mid.to_bits() + 1)]);
                if mid.to_bits() > 0 {
                    points.push(f32::from_bits(mid.to_bits() - 1));
                }
            }
        }
        for k in -2560i32..=2560 {
            let edge = k as f32 / 64.0;
            for step in (-4096i32..=4096).step_by(37) {
                points.push(edge + step as f32 * 2f32.powi(-24));
            }
        }
        let mut checked = 0;
        for &p in &points {
            for b in [p, -p] {
                // Either zero reads level `lod` alike.
                assert_eq!(
                    (metal_bias_of(b) + 0.0).to_bits(),
                    (reference(&table, b) + 0.0).to_bits(),
                    "bias {b:e} ({:#010x})",
                    b.to_bits()
                );
                checked += 1;
            }
        }
        assert!(checked > 100_000, "{checked} biases");
        assert!(metal_bias_of(f32::NAN).is_nan());
        for (b, want) in [
            (40.0, 31.984375),
            (32.0, 31.984375),
            (31.99, 31.984375),
            (1e30, 31.984375),
            (f32::INFINITY, 31.984375),
            (-32.0, -32.0),
            (-40.0, -32.0),
            (f32::NEG_INFINITY, -32.0),
            (-1e-6, -1.0 / 64.0),
            (-2f32.powi(-25), 0.0),
            (1e-6, 0.0),
            (0.015624, 0.015625),
            (-0.0, 0.0),
        ] {
            assert_eq!(metal_bias_of(b), want, "bias {b:e}");
        }
    }
}
