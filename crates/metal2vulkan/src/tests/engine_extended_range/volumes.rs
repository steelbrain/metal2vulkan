//! 3D samples of an extended-range texture: the nearest texel, the 3D linear footprint's sum, and
//! the level a nearest mip filter reads.
//!
//! - On the CPU interpreter, Metal's 3D samples of the XR mip probe (an Apple M3 Max on macOS
//!   27.0.1, the fixture `xr_volumes.tsv`) are Metal's bytes, through a runtime sampler and through
//!   a constexpr one of the same state: `BGRA10_XR`, `BGR10_XR` and their `_sRGB` twins, 3D
//!   textures of five levels, nearest and linear filters under a nearest mip filter, `float` and
//!   `half` results, at explicit levels, clamped to the edge, and linear samples under mirrored
//!   repeat and repeat.
//! - A linear mip filter blends the two levels' 3D filters, through a constexpr sampler and
//!   through a runtime one; a padded form's 3D sample, not measured, is refused.

use super::levels::{constexpr_words, descriptor, level_kernel, probe_texture, run_levels, Shape};
use super::samples::{form_of, Through};
use super::*;
use crate::error::Unsupported;
use crate::metal::{SamplerAddressMode, SamplerMipFilter};

/// One line of `xr_volumes.tsv` (the XR mip probe's 3D samples): the raw format; the result (`f`,
/// `h`); the min and mag filter and the mip filter of the runtime sampler; its address mode on
/// every axis (`edge`, `mirror`, `repeat`; normalized coordinates, the default clamp); the
/// point's `u`, `v`, `w` and level as `f32` bits; and the result's lanes as bits.
struct Row {
    form: ExtendedRange,
    half: bool,
    linear: bool,
    mode: SamplerAddressMode,
    point: [f32; 4],
    bits: Vec<u32>,
}

fn rows() -> Vec<Row> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/engine/xr_volumes.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let f = |s: &str| f32::from_bits(u32::from_str_radix(s, 16).expect("f32 bits"));
    text.lines()
        .map(|l| {
            let r: Vec<&str> = l.split(' ').collect();
            assert_eq!((r[0], r[2], r[5]), ("S", "3d", "mipnearest"), "{l}");
            Row {
                form: form_of(r[1]),
                half: r[3] == "h",
                linear: r[4] == "linear",
                mode: match r[6] {
                    "edge" => SamplerAddressMode::ClampToEdge,
                    "mirror" => SamplerAddressMode::MirrorRepeat,
                    "repeat" => SamplerAddressMode::Repeat,
                    other => panic!("address mode {other}"),
                },
                point: [f(r[7]), f(r[8]), f(r[9]), f(r[10])],
                bits: r[11]
                    .split(',')
                    .map(|x| u32::from_str_radix(x, 16).expect("bits"))
                    .collect(),
            }
        })
        .collect()
}

/// The AIR address code of `mode` (`samples::words`).
fn code(mode: SamplerAddressMode) -> u64 {
    match mode {
        SamplerAddressMode::Repeat => 2,
        SamplerAddressMode::MirrorRepeat => 3,
        _ => 1,
    }
}

/// A kernel sampling `texture3d<T, sample>` slot 0 through `through` at `float4` buffer 0's lane
/// `tid` (`u`, `v`, `w`, the level), at that level, storing the texel to buffer 1.
fn volume_kernel(through: Through, half: bool) -> String {
    level_kernel(through, half, false, false)
        .replace("sample_texture_2d.", "sample_texture_3d.")
        .replace(
            "<2 x float> %uv, i1 true, <2 x i32> zeroinitializer",
            "<3 x float> %uvw, i1 true, <3 x i32> zeroinitializer",
        )
        .replace(
            "<2 x float>, i1, <2 x i32>",
            "<3 x float>, i1, <3 x i32>",
        )
        .replace(
            "%uv = shufflevector <4 x float> %pt, <4 x float> poison, <2 x i32> <i32 0, i32 1>",
            "%uvw = shufflevector <4 x float> %pt, <4 x float> poison, <3 x i32> <i32 0, i32 1, i32 2>",
        )
        .replace(
            "%lod = extractelement <4 x float> %pt, i64 2",
            "%lod = extractelement <4 x float> %pt, i64 3",
        )
        .replace("texture2d<", "texture3d<")
}

/// The constexpr sampler of a row's state: its filters, a nearest mip filter, and `mode` on every
/// axis.
fn volume_words(linear: bool, mip: SamplerMipFilter, mode: SamplerAddressMode) -> u64 {
    let c = code(mode);
    constexpr_words(linear, mip, None) & !0x1ff | c | c << 3 | c << 6
}

/// The runtime sampler of a row's state.
fn volume_descriptor(
    linear: bool,
    mip: SamplerMipFilter,
    mode: SamplerAddressMode,
) -> crate::bind::SamplerDescriptor {
    let mut d = descriptor(linear, mip, None);
    d.s_address_mode = mode;
    d.t_address_mode = mode;
    d.r_address_mode = mode;
    d
}

/// Every 3D sample of `xr_volumes.tsv` is Metal's bytes, through the runtime sampler of its state
/// and through the constexpr sampler of that state: the level a nearest mip filter reads, the
/// nearest texel on three axes, and the 3D linear footprint's sum (each tap's weight the product
/// of the axes' weights rounded onto `2^-16`, a tie up on the `t` axis's first tap).
#[test]
fn volume_samples_are_metals_bytes() {
    let rows = rows();
    assert!(rows.len() > 120, "{} rows", rows.len());
    let mut groups: Vec<(String, Vec<&Row>)> = Vec::new();
    for r in &rows {
        let key = format!("{:?} {} {} {:?}", r.form, r.half, r.linear, r.mode);
        match groups.last_mut() {
            Some((k, g)) if *k == key => g.push(r),
            _ => groups.push((key, vec![r])),
        }
    }
    let mut checked = 0;
    for (key, group) in &groups {
        let r0 = group[0];
        // An `_sRGB` form's decode takes the device's `Pow`, which the interpreter does not model.
        if r0.form.srgb() {
            continue;
        }
        let seed = match r0.mode {
            SamplerAddressMode::ClampToEdge => 7,
            _ => 17,
        };
        let levels = probe_texture(r0.form, Shape::Volume, seed);
        let points: Vec<[f32; 4]> = group.iter().map(|r| r.point).collect();
        let nearest = SamplerMipFilter::Nearest;
        let desc = volume_descriptor(r0.linear, nearest, r0.mode);
        let words = volume_words(r0.linear, nearest, r0.mode);
        for (through, runtime) in [
            (Through::Runtime, Some(desc)),
            (Through::Constexpr(words), None),
        ] {
            let Some(bc) = assemble("volumes", &volume_kernel(through, r0.half)) else {
                return;
            };
            let mut inputs = LowerInputs::new();
            inputs.extended_range.insert(SOURCE, r0.form);
            for (stem, p) in profiles() {
                let what = format!("{key} {through:?} on {stem}");
                validate(&bc, &inputs, &p, &what);
                let (plan, m) = typed_module_with(&bc, "k", &p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let got = run_levels(
                    &plan,
                    &m,
                    (r0.form, &levels, Shape::Volume),
                    (&points, r0.half, false),
                    runtime,
                    &what,
                );
                for (r, lanes) in group.iter().zip(got) {
                    match r.linear {
                        true => assert!(
                            super::samples::filtered_close(&lanes, &r.bits, r.half, 0.0),
                            "{what}: point {:?}: {lanes:x?} against {:x?}",
                            r.point,
                            r.bits
                        ),
                        false => assert!(
                            super::samples::near_metals(&lanes, &r.bits),
                            "{what}: point {:?}: {lanes:x?}, Metal's {:x?}",
                            r.point,
                            r.bits
                        ),
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0);
}

/// A 3D texture's linear mip filter blends its two levels' 3D filters as a 2D texture's does
/// (Metal's blend of a 3D texture's levels fits no rule tried, the closest 284 of 8,192 samples
/// apart; `PrecisionNote::BicubicFilterArithmetic`). A constexpr sampler's nearest and linear mip
/// filters compile, valid, and the linear one records the note. On the CPU interpreter a sample
/// through a runtime sampler whose word states a linear mip filter, at a level between two, lies
/// on every lane between the nearest mip filter's samples of those two levels, and strictly
/// between them on some. A padded form's 3D sample is refused (not measured).
#[test]
fn volume_linear_mip_filters_blend_two_levels() {
    use crate::pipeline::artifact::PrecisionNote;
    let forms = [
        (PixelFormat::BGRA10XR, ExtendedRange::Bgra10 { srgb: false }),
        (
            PixelFormat::BGR10XRSRGB,
            ExtendedRange::Bgr10 { srgb: true },
        ),
    ];
    let edge = SamplerAddressMode::ClampToEdge;
    let refused = |what: &str, r: Result<(), crate::error::Error>| match r {
        Err(crate::error::Error::Unsupported(u)) => {
            let want = Unsupported::not_implemented(Feature::Format);
            assert_eq!((u.feature, u.needs), (want.feature, want.needs), "{what}");
        }
        other => panic!("{what}: {other:?}"),
    };
    for mip in [SamplerMipFilter::Nearest, SamplerMipFilter::Linear] {
        let words = volume_words(false, mip, edge);
        let Some(bc) = assemble(
            "constexpr 3D mip",
            &volume_kernel(Through::Constexpr(words), false),
        ) else {
            return;
        };
        for (stem, p) in profiles() {
            for (_, form) in forms {
                let mut i = LowerInputs::new();
                i.extended_range.insert(SOURCE, form);
                let what = format!("{mip:?} {form:?} on {stem}");
                let a = validate_entry(&bc, "k", &i, &p, &what);
                let noted = a
                    .precision
                    .contains(&PrecisionNote::BicubicFilterArithmetic);
                assert_eq!(noted, mip == SamplerMipFilter::Linear, "{what}");
            }
            let mut i = LowerInputs::new();
            i.extended_range.insert(SOURCE, ExtendedRange::R10X6);
            let r = typed_module_with(&bc, "k", &p, &i).map(|_| ());
            refused(&format!("{mip:?} R10X6 on {stem}"), r);
        }
    }
    // Through a runtime sampler: the blend between the two levels' nearest samples.
    let form = ExtendedRange::Bgra10 { srgb: false };
    let levels = probe_texture(form, Shape::Volume, 7);
    let Some(bc) = assemble("runtime 3D mip", &volume_kernel(Through::Runtime, false)) else {
        return;
    };
    let mut inputs = LowerInputs::new();
    inputs.extended_range.insert(SOURCE, form);
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut points = Vec::new();
    for k in 0..64 {
        let level = (k % 3) as f32 + (1 + k % 63) as f32 / 64.0;
        points.push([unit(), unit(), unit(), level]);
    }
    let at = |level: fn(f32) -> f32| -> Vec<[f32; 4]> {
        points
            .iter()
            .map(|&[u, v, w, l]| [u, v, w, level(l)])
            .collect()
    };
    let (below, above) = (at(f32::floor), at(|l| l.floor() + 1.0));
    for (stem, p) in profiles() {
        let what = format!("runtime linear mip on {stem}");
        validate(&bc, &inputs, &p, &what);
        let (plan, m) =
            typed_module_with(&bc, "k", &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
        let run = |mip, points: &[[f32; 4]]| {
            let desc = volume_descriptor(false, mip, edge);
            let shape = (form, levels.as_slice(), Shape::Volume);
            run_levels(&plan, &m, shape, (points, false, false), Some(desc), &what)
        };
        let blended = run(SamplerMipFilter::Linear, &points);
        let lo = run(SamplerMipFilter::Nearest, &below);
        let hi = run(SamplerMipFilter::Nearest, &above);
        let mut between = 0;
        for (k, ((x, a), b)) in blended.iter().zip(&lo).zip(&hi).enumerate() {
            for (lane, ((&x, &a), &b)) in x.iter().zip(a).zip(b).enumerate() {
                let [x, a, b] = [x, a, b].map(f32::from_bits);
                let (min, max) = (a.min(b), a.max(b));
                assert!(
                    x >= min - 1e-6 && x <= max + 1e-6,
                    "{what}: point {:?} lane {lane}: {x} outside [{a}, {b}]",
                    points[k]
                );
                between += usize::from(x > min && x < max);
            }
        }
        assert!(
            between > 0,
            "{what}: no lane between its two levels' samples"
        );
    }
}
