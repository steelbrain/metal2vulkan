//! Texture texels end to end on the CPU interpreter's image model.
//!
//! The `texture_ops` fixture's kernels run on the interpreter with bound images (each image holds
//! its texels as the four 32-bit components of its sampled type) and must compute their Metal
//! results in both scheduling orders, on every committed profile that compiles them without
//! runtime inputs:
//!
//! - texel buffers: a uniform texel buffer read, doubled, written to a storage texel buffer;
//! - a read_write texture read, written, fenced, and read again;
//! - cube and cube-array reads through the 2D-array view (face + 6 x cube), cube queries;
//! - size, array-size, level, sample-count queries, and `is_null_texture` of a bound texture;
//! - 16-bit signed texels (sign-extended to the int texel on write) and a `half` 3D read at a level;
//! - a depth read and a multisampled integer read.
//!
//! Containment: the interpreter traps any access outside an image, so a dispatch that overruns
//! its image on a profile without robust image access (for a texel buffer, on every profile)
//! completes only because the shader checks its reads and guards its writes, and the in-range
//! texels are exact. `engine_texture_oob` checks the out-of-bounds
//! values themselves.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

use std::collections::BTreeMap;

use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceDescription};
use crate::error::Error;
use crate::lower::select::Plan;
use crate::metal::PixelFormat;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{engine_dir, llvm_assemble, typed_module, AssembleError};
use crate::spirv::interp::{
    run_with_images, Buffer, Config, Image, InterpError, Order, Resources, TrapKind,
};
use crate::spirv::ir::TypedModule;
use crate::tests::identity_harness;

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("texture_ops.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected texture_ops: {why}"),
    }
}

/// `stem` with the robustness features in `drop` removed.
fn without(stem: &str, drop: &[VkFeature]) -> DeviceProfile {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    for f in drop {
        desc.features.remove(f);
    }
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// Every committed profile, and two without any robustness (so the shader contains itself).
/// Half `h` as profile `p`'s rounding answers it on the interpreter: itself, but in
/// `QuantizeForm::Device` (no `shaderFloat16`), whose quantize alone rounds, a half denormal is the
/// zero of its sign.
fn quantized(p: &DeviceProfile, h: u16) -> u16 {
    let device = crate::lower::arith::narrow::quantize_form(p)
        == crate::spirv::builder::QuantizeForm::Device;
    match device && h & 0x7C00 == 0 {
        true => h & 0x8000,
        false => h,
    }
}

fn profiles() -> Vec<(String, DeviceProfile)> {
    let mut out = crate::spirv::testing::committed_profiles().expect("profiles");
    let all = [VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2];
    for stem in ["moltenvk-m3", "lavapipe"] {
        out.push((format!("{stem} unrobust"), without(stem, &all)));
    }
    out
}

/// Reads are checked and writes guarded for images on `p`.
fn contains_images(p: &DeviceProfile) -> bool {
    let f = p.fields();
    !f.images.robust_image_access
}

/// The module of `entry` on `p`, or `None` when `p` needs a runtime input for it, or refuses a
/// storage read without a format the device cannot make (`IdentityCause::StorageTextureFormat`).
fn module(bc: &[u8], entry: &str, stem: &str, p: &DeviceProfile) -> Option<(Plan, TypedModule)> {
    use crate::error::{Cause, IdentityCause};
    match typed_module(bc, entry, p) {
        Ok(m) => Some(m),
        Err(Error::NeedsInput(_)) => None,
        Err(Error::Unsupported(u))
            if u.cause == Some(Cause::Identity(IdentityCause::StorageTextureFormat))
                && !p.fields().images.storage_read_without_format =>
        {
            None
        }
        Err(e) => panic!("{stem}: {entry}: {e}"),
    }
}

/// Resources of a dispatch of 1x1x1 threadgroups, `[[buffer(i)]]` holding `init[i]`.
fn resources(plan: &Plan, init: &[Vec<u8>]) -> Resources {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([1, 1, 1]));
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    // A single-region dispatch (the region is unused) with every buffer bound at its start.
    for f in &plan.push.fields {
        match (f.field, f.loc) {
            (PushField::SlotBindOffset(_) | PushField::DispatchRegion, PushLoc::Push { .. }) => {}
            // 0: no channel narrower than the written word, every integer lane as written (the
            // interpreter's images hold words; the kernels write in-range values).
            (PushField::TextureIntegerChannels(_), PushLoc::Push { .. }) => {}
            // `run_both` fills them for the images it places.
            (field, _) if identity_harness::fills(field) => {}
            other => panic!("unexpected push field {other:?}"),
        }
    }
    let buffers: Vec<Buffer> = init
        .iter()
        .enumerate()
        .map(|(i, b)| Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: i as u32,
            }),
            address: None,
            bytes: b.clone(),
        })
        .collect();
    Resources {
        buffers,
        push,
        spec,
    }
}

/// The placeholder slot of an image of texture slot `index`, which `run_both` places as the plan
/// reaches the slot.
fn texture(index: u32) -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Kernel,
        kind: crate::spirv::testing::heap_image(),
        index,
    }
}

/// Run over `grid` threadgroups of one thread in both scheduling orders, with `images` placed as
/// `plan` reaches their slots, each resource ID carrying a four-channel format's word; both
/// orders must agree.
fn run_both(
    plan: &Plan,
    m: &TypedModule,
    res: &Resources,
    images: &[Image],
    grid: [u32; 3],
) -> Result<(Vec<Vec<u8>>, Vec<Image>), InterpError> {
    let placed = identity_harness::place(plan, images);
    let res = placed.bind(m, res.clone(), |_| {
        identity_harness::word(PixelFormat::RGBA32Float)
    });
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: grid,
            order,
            ..Config::default()
        };
        let (o, imgs) = run_with_images(m, &cfg, res.clone(), placed.images.clone())?;
        outs.push((o.buffers, placed.unplace(imgs)));
    }
    assert_eq!(outs[0], outs[1], "scheduling orders disagree");
    Ok(outs.swap_remove(0))
}

fn fl(x: f32) -> u32 {
    x.to_bits()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `dst[i] = src[i] * 2` over a texel buffer of `N` texels: on every profile a grid of `N + 3`
/// threads checks its reads and drops its writes past the end.
#[test]
fn texel_buffers_double_their_input() {
    const N: u32 = 5;
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "texel_buffers", &stem, &p) else {
            continue;
        };
        let mut src = Image::new(texture(0), [N, 1, 1], 1, 1, 1);
        for (i, t) in src.texels.iter_mut().enumerate() {
            let x = i as f32;
            *t = [fl(x), fl(-x), fl(0.5 + x), fl(1.0)];
        }
        let dst = Image::new(texture(1), [N, 1, 1], 1, 1, 1);
        let res = resources(&plan, &[]);
        let (_, imgs) = run_both(&plan, &m, &res, &[src, dst], [N + 3, 1, 1])
            .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        for (i, t) in imgs[1].texels.iter().enumerate() {
            let x = i as f32;
            assert_eq!(
                *t,
                [fl(2.0 * x), fl(-2.0 * x), fl(1.0 + 2.0 * x), fl(2.0)],
                "{stem} texel {i}"
            );
        }
        ran += 1;
    }
    assert!(ran > 0, "ran {ran}");
}

/// `t = 2 * (t + (1, 2, 3, 4))` per texel of a 2x2 read_write texture; on a profile that contains
/// images, a 4x3 grid checks its reads and drops its writes outside the texture.
#[test]
fn read_write_fence_rereads_its_own_write() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    let mut overran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "read_write_fence", &stem, &p) else {
            continue;
        };
        let mut t = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
        for (i, x) in t.texels.iter_mut().enumerate() {
            let i = i as u32;
            *x = [i, 10 * i, u32::MAX - i, 7];
        }
        let grid = if contains_images(&p) {
            overran += 1;
            [4, 3, 1]
        } else {
            [2, 2, 1]
        };
        let res = resources(&plan, &[]);
        let (_, imgs) =
            run_both(&plan, &m, &res, &[t], grid).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        for (i, x) in imgs[0].texels.iter().enumerate() {
            let i = i as u32;
            let want = [
                (i + 1).wrapping_mul(2),
                (10 * i + 2).wrapping_mul(2),
                (u32::MAX - i).wrapping_add(3).wrapping_mul(2),
                22,
            ];
            assert_eq!(*x, want, "{stem} texel {i}");
        }
        ran += 1;
    }
    assert!(ran > 0 && overran > 0, "ran {ran}, overran {overran}");
}

/// Each query reads its image: level sizes halve, array sizes and level and sample counts are the
/// bound image's, and a bound texture is not null.
#[test]
fn queries_read_the_bound_images() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "queries", &stem, &p) else {
            continue;
        };
        let images = [
            Image::new(texture(0), [8, 4, 1], 3, 3, 1),
            Image::new(texture(1), [4, 4, 2], 1, 1, 1),
            Image::new(texture(2), [6, 4, 1], 1, 1, 4),
            Image::new(texture(3), [5, 5, 1], 1, 1, 1),
        ];
        let res = resources(&plan, &[vec![0; 36]]);
        let (bufs, _) = run_both(&plan, &m, &res, &images, [1, 1, 1])
            .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        assert_eq!(words(&bufs[0]), [4, 2, 3, 3, 2, 4, 6, 5, 0], "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// A `short` texel is the low half of its int texel: `x - 1` is written sign-extended (a negative
/// short stays negative in the int texel); a `half` read at level 1 rounds each component.
#[test]
fn short_texels_sign_extend_and_half_reads_round() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "short_texels", &stem, &p) else {
            continue;
        };
        let mut s = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
        for (i, t) in s.texels.iter_mut().enumerate() {
            let i = i as i32;
            *t = [(-5 - i) as u32, (7 + i) as u32, i16::MIN as i32 as u32, 0];
        }
        let d = Image::new(texture(1), [2, 2, 1], 1, 1, 1);
        let mut h = Image::new(texture(2), [4, 4, 2], 1, 2, 1);
        // Every thread reads its own texel of level 1 into the same output: all hold one value.
        // 1 + 2^-12 is between two halves and rounds to even (1.0).
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let at = h.index(1, 0, 0, [x, y, 0]).expect("texel");
            h.texels[at] = [fl(1.5), fl(-0.25), fl(1.0 + 1.0 / 4096.0), fl(3.0)];
        }
        let res = resources(&plan, &[vec![0; 8]]);
        let (bufs, imgs) = run_both(&plan, &m, &res, &[s, d, h], [2, 2, 1])
            .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        for (i, t) in imgs[1].texels.iter().enumerate() {
            let i = i as i32;
            assert_eq!(
                *t,
                [(-6 - i) as u32, (6 + i) as u32, i16::MAX as u32, u32::MAX],
                "{stem} texel {i}"
            );
        }
        let halves: Vec<u16> = bufs[0]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(halves, [0x3E00, 0xB400, 0x3C00, 0x4200], "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// A `half` read rounds its `f32` texel to nearest even, half denormals kept, on every profile,
/// with no class of the bound format, and records `PrecisionNote::HalfTexelConversion`. On a
/// profile without `shaderFloat16` the rounding is the device's quantize alone
/// (`PrecisionNote::NativeHalfQuantize`), whose result below the smallest normal half the
/// interpreter gives as the zero of its sign.
#[test]
fn half_reads_round_their_texel_to_nearest_even() {
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = fixture() else {
        return;
    };
    let texel = [2f32.powi(-20), 65520.0, 1.0 + 1.0 / 4096.0, 3.0];
    let want: [u16; 4] = [0x0010, 0x7C00, 0x3C00, 0x4200];
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "short_texels", &stem, &p) else {
            continue;
        };
        assert!(
            plan.precision.contains(&PrecisionNote::HalfTexelConversion),
            "{stem}"
        );
        let s = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
        let d = Image::new(texture(1), [2, 2, 1], 1, 1, 1);
        let mut h = Image::new(texture(2), [4, 4, 2], 1, 2, 1);
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let at = h.index(1, 0, 0, [x, y, 0]).expect("texel");
            h.texels[at] = texel.map(fl);
        }
        let res = resources(&plan, &[vec![0; 8]]);
        let (bufs, _) = run_both(&plan, &m, &res, &[s, d, h], [2, 2, 1])
            .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let halves: Vec<u16> = bufs[0]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(halves, want.map(|h| quantized(&p, h)), "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// A `half` read keeps the texel's exact value: a half-float texel, which the device decodes to its
/// exact `f32` value, reads back bit for bit, every half subnormal, both zeros, both infinities and
/// `±65504` included, and a NaN as a NaN, its bits the rounding's (`DeviceNanEncoding`); a 32-bit
/// float texel rounds to nearest even onto the half grid, subnormals kept, past `65504` to the
/// infinity. On a profile without `shaderFloat16` the rounding is the device's quantize alone
/// (`PrecisionNote::NativeHalfQuantize`), whose result below the smallest normal half the
/// interpreter gives as the zero of the input's sign; every other answer is the same.
#[test]
fn half_reads_keep_subnormals_zeros_infinities_and_nans() {
    let Some(bc) = fixture() else {
        return;
    };
    // The `f32` decode of half `h`: its value, or the NaN of its sign and payload.
    let wide = |h: u16| -> u32 {
        let sign = u32::from(h & 0x8000) << 16;
        let e = u32::from(h >> 10 & 0x1F);
        let m = u32::from(h & 0x3FF);
        sign | match e {
            0x1F => 0x7F80_0000 | m << 13,
            0 => (m as f32 * 2f32.powi(-24)).to_bits(),
            _ => (e + 112) << 23 | m << 13,
        }
    };
    let halves: [[u16; 4]; 5] = [
        [0x0001, 0x8001, 0x03FF, 0x83FF],
        [0x0000, 0x8000, 0x7C00, 0xFC00],
        [0x7BFF, 0xFBFF, 0x0400, 0x8200],
        [0x7E00, 0x7E01, 0xFD55, 0x7C01],
        [0x0155, 0x82AA, 0x7FFF, 0x3C00],
    ];
    let mut sets: Vec<([u32; 4], [u16; 4])> = halves.iter().map(|h| (h.map(wide), *h)).collect();
    // 32-bit float texels: 1.5 · 2^-24 (a tie, to the even 0x0002), 2^-25 (a tie, to +0),
    // 2^-25 one ulp up (0x0001), and 65520 (a tie past 65504, to the infinity).
    sets.push((
        [0x33C0_0000, 0x3300_0000, 0xB300_0001, 0x477F_F000],
        [0x0002, 0x0000, 0x8001, 0x7C00],
    ));
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "short_texels", &stem, &p) else {
            continue;
        };
        for (texel, want) in &sets {
            let s = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
            let d = Image::new(texture(1), [2, 2, 1], 1, 1, 1);
            let mut h = Image::new(texture(2), [4, 4, 2], 1, 2, 1);
            for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let at = h.index(1, 0, 0, [x, y, 0]).expect("texel");
                h.texels[at] = *texel;
            }
            let res = resources(&plan, &[vec![0; 8]]);
            let (bufs, _) = run_both(&plan, &m, &res, &[s, d, h], [2, 2, 1])
                .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            let got: Vec<u16> = bufs[0]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let nan = |h: u16| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
            let want = want.map(|h| quantized(&p, h));
            let same = got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(&g, &w)| g == w || (nan(g) && nan(w)));
            assert!(
                same,
                "{stem}: texel {texel:08x?}: {got:04x?} for {want:04x?}"
            );
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// A depth read is the texel's first component, the device's value with no class of the bound
/// format; a multisampled read reads its sample.
#[test]
fn depth_and_multisample_reads_read_their_texel() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "depth_ms", &stem, &p) else {
            continue;
        };
        let mut dp = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
        dp.texels[0] = [fl(0.75), fl(9.0), fl(9.0), fl(9.0)];
        let mut ms = Image::new(texture(1), [2, 2, 1], 1, 1, 4);
        for sample in 0..4 {
            let i = ms.index(0, 0, sample, [0, 0, 0]).expect("texel");
            ms.texels[i] = [0, (-3 - sample as i32) as u32, 0, 0];
        }
        let res = resources(&plan, &[vec![0; 8]]);
        let (bufs, _) = run_both(&plan, &m, &res, &[dp, ms], [1, 1, 1])
            .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        assert_eq!(words(&bufs[0]), [fl(0.75), fl(-5.0)], "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// Without containment of its own, an access outside the image is the interpreter's trap, never a
/// neighbouring texel: a robust profile leaves out-of-range accesses to the device.
#[test]
fn an_uncontained_overrun_traps() {
    let Some(bc) = fixture() else {
        return;
    };
    let mut ran = 0;
    for (stem, p) in profiles() {
        if contains_images(&p) {
            continue;
        }
        let Some((plan, m)) = module(&bc, "read_write_fence", &stem, &p) else {
            continue;
        };
        let t = Image::new(texture(0), [2, 2, 1], 1, 1, 1);
        let placed = identity_harness::place(&plan, &[t]);
        let res = placed.bind(&m, resources(&plan, &[]), |_| {
            identity_harness::word(PixelFormat::RGBA32Float)
        });
        let cfg = Config {
            workgroups: [3, 2, 1],
            ..Config::default()
        };
        match run_with_images(&m, &cfg, res, placed.images.clone()) {
            Err(InterpError::Trap(trap)) => assert!(
                matches!(trap.kind, TrapKind::ImageOutOfBounds { .. }),
                "{stem}: {trap:?}"
            ),
            other => panic!("{stem}: {other:?}"),
        }
        ran += 1;
    }
    assert!(ran > 0);
}
