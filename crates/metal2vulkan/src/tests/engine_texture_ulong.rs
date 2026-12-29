//! Metal's `ulong` textures end to end on the CPU interpreter's image model, on every committed
//! profile that compiles them, one with `robustImageAccess` but not `robustImageAccess2`, and two
//! without any robustness: the owned fixture `unk_ulong_rw`.
//!
//! Metal binds only an `RG32Uint` texture to a `ulong` texture parameter, its low word in R and
//! its high word in G; a read returns `(v, 0, 0, 1)`, `(0, 0, 0, 1)` out of bounds, and a write
//! stores lane 0 only (measured on Apple M3 Max). The slot is an `RG32` unsigned image declared
//! `Rg32ui`, whose two words the shader joins and splits, so no 64-bit image is needed:
//!
//! - reads and writes of 1D, 1D array, 2D (16-bit coordinates), 2D array, 3D, and buffer
//!   textures, in and out of bounds on each axis, under each containment class;
//! - a sample-access read (`OpImageFetch`), a read-access read at 16-bit coordinates, and a
//!   write-access write;
//! - the interface states each slot's `ulong` texel, and the module declares no 64-bit image.
//!
//! A profile without `shaderStorageImageExtendedFormats` declares the storage images without a
//! format, so no profile needs a 64-bit integer for them. Previously each kernel was refused
//! `UnknownIntrinsic`, so these tests fail without it. A profile without a capability a kernel
//! needs (six storage images, a storage format) refuses it with the typed device gap, which the
//! tests accept and count.
//!
//! Metal's `ulong` `atomic_{min,max}` (the owned fixtures `unk_ulong_atomics` and `word_texels`)
//! compare the texel's unsigned 64-bit value and return nothing. Each is one 64-bit atomic: of an
//! `R64_UINT` view of the texture, or of a texture buffer's memory. The interpreter models no image
//! of 64-bit texels, so these tests hold the modules, and the conformance family `word_texels` what
//! they do on a device.

use std::collections::BTreeMap;

use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::error::{Capability, Error, Feature, Needs};
use crate::library::FunctionArtifact;
use crate::lower::select::Plan;
use crate::metal::PixelFormat;
use crate::pipeline::interface::SlotInterface;
use crate::pipeline::sym::{
    HandleClass, PushField, ResourceKind, ResourceSlot, SampledType, SlotClass, Stage,
};
use crate::pipeline::testing::{
    compile, count_op, engine_dir, engine_fixture, link_and_validate, llvm_assemble, profile,
    profile_without, spirv_insts, texture_slot, typed_module,
};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Order, Resources};
use crate::spirv::ir::TypedModule;
use crate::spirv::testing::committed_profiles;
use crate::spv::Op;

use super::identity_harness;

const OP_TYPE_INT: u16 = crate::spv::Op::TypeInt as u16;
const OP_TYPE_IMAGE: u16 = crate::spv::Op::TypeImage as u16;
const OP_CAPABILITY: u16 = crate::spv::Op::Capability as u16;
const FORMAT_UNKNOWN: u32 = 0;
const FORMAT_RG32UI: u32 = 35;
const FORMAT_R64UI: u32 = crate::spv::ImageFormat::R64ui as u32;
/// `Int64ImageEXT`.
const CAPABILITY_INT64_IMAGE: u32 = 5016;

/// Every committed profile, `moltenvk-m3` with `robustImageAccess` but not `robustImageAccess2`,
/// and `moltenvk-m3` and `lavapipe` without robustness.
fn profiles() -> Vec<(String, DeviceProfile)> {
    let mut out = committed_profiles().expect("profiles");
    out.push((
        "moltenvk-m3 robust1".into(),
        profile_without("moltenvk-m3", &[VkFeature::RobustImageAccess2]).expect("profile"),
    ));
    let all = [VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2];
    for stem in ["moltenvk-m3", "lavapipe"] {
        out.push((
            format!("{stem} unrobust"),
            profile_without(stem, &all).expect("profile"),
        ));
    }
    out
}

/// What the interpreter's image does outside itself on `p`: the device's texel for an `RG32` view,
/// `(0, 0, 0, 1)`, and its discarded write where the device's image robustness covers the access;
/// a poisoned texel where the device discards writes but the shader checks reads; a trap where the
/// shader contains both, as it does for every texel buffer (`buffer`).
fn robust(p: &DeviceProfile, buffer: bool) -> Option<[u32; 4]> {
    let f = p.fields();
    if buffer {
        None
    } else if f.images.robust_image_access2 {
        Some([0, 0, 0, 1])
    } else if f.images.robust_image_access {
        Some([0xDEAD_BEEF; 4])
    } else {
        None
    }
}

/// The plan and module of `entry` on `p`; every module also links and passes L3 . `None` when `p`
/// lacks a capability it needs (a typed device gap); any other refusal, a runtime input included (a
/// `ulong` slot's format is Metal's one), fails the test.
fn module(bc: &[u8], entry: &str, stem: &str, p: &DeviceProfile) -> Option<(Plan, TypedModule)> {
    match typed_module(bc, entry, p) {
        Ok(m) => {
            let a = compile(bc, entry, p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
            Some(m)
        }
        Err(Error::Unsupported(u)) if matches!(u.needs, Needs::AnyOf(_)) => None,
        Err(e) => panic!("{stem}: {entry}: {e}"),
    }
}

/// Resources of a dispatch of 1x1x1 threadgroups, `[[buffer(0)]]` holding `out` bytes.
fn resources(plan: &Plan, out: usize) -> Resources {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([1, 1, 1]));
    let push = super::identity_harness::push_block(plan, super::identity_harness::no_region);
    Resources {
        buffers: vec![Buffer {
            slot: Some(ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index: 0,
            }),
            address: None,
            bytes: vec![0xAB; out],
        }],
        push,
        spec,
    }
}

/// The output buffer and the images after a run over `lanes` threadgroups of one thread, in both
/// scheduling orders, which must agree. Each image of `images` names its texture slot; the run
/// places them in their set-1 arrays (`RG32Uint` textures) and gives them back in their order.
fn run_both(
    plan: &Plan,
    m: &TypedModule,
    res: &Resources,
    images: &[Image],
    lanes: u32,
) -> (Vec<u64>, Vec<Image>) {
    let placed = identity_harness::place(plan, images);
    let rg32 = identity_harness::word(PixelFormat::RG32Uint);
    let res = placed.bind(m, res.clone(), |_| rg32);
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [lanes, 1, 1],
            order,
            ..Config::default()
        };
        let (o, imgs) = run_with_images(m, &cfg, res.clone(), placed.images.clone())
            .unwrap_or_else(|e| panic!("interpreter: {e:?}"));
        let words: Vec<u64> = o.buffers[0]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        let texels: Vec<Vec<[u32; 4]>> = imgs.iter().map(|i| i.texels.clone()).collect();
        outs.push((words, texels, imgs));
    }
    assert_eq!(outs[0].0, outs[1].0, "scheduling orders disagree");
    assert_eq!(outs[0].1, outs[1].1, "scheduling orders disagree");
    let (words, _, imgs) = outs.swap_remove(0);
    (words, placed.unplace(imgs))
}

/// The `RG32Uint` words of texel `n` of slot `s` and its `ulong` (low word first).
fn texel(s: u32, n: u32) -> ([u32; 4], u64) {
    let lo = 0xA000_0000 | s << 20 | n;
    let hi = 0x0B00_0000 | s << 20 | n << 4;
    ([lo, hi, 0, 1], u64::from(hi) << 32 | u64::from(lo))
}

/// One `ulong` texture of the fixture: its extent, layers, and how thread `t` addresses it.
struct Shape {
    extent: [u32; 3],
    layers: u32,
    /// `(x, y, z, layer)` of thread `t`.
    at: fn(u32) -> [u32; 4],
}

fn xyz(t: u32) -> [u32; 3] {
    if t < 10 {
        [t, t & 1, (t >> 1) & 1]
    } else {
        [t & 7, 2, 2]
    }
}

/// The fixture's six textures, slot by slot.
fn shapes() -> [Shape; 6] {
    [
        Shape {
            extent: [8, 1, 1],
            layers: 1,
            at: |t| [t, 0, 0, 0],
        },
        Shape {
            extent: [8, 1, 1],
            layers: 2,
            at: |t| [xyz(t)[0], 0, 0, xyz(t)[1]],
        },
        Shape {
            extent: [8, 2, 1],
            layers: 1,
            at: |t| [xyz(t)[0], xyz(t)[1], 0, 0],
        },
        Shape {
            extent: [8, 2, 1],
            layers: 2,
            at: |t| [xyz(t)[0], xyz(t)[1], 0, xyz(t)[1]],
        },
        Shape {
            extent: [8, 2, 2],
            layers: 1,
            at: |t| {
                let [x, y, z] = xyz(t);
                [x, y, z, 0]
            },
        },
        Shape {
            extent: [8, 1, 1],
            layers: 1,
            at: |t| [t, 0, 0, 0],
        },
    ]
}

/// The texel index of `at` in an image of `shape`, `None` outside it.
fn index(img: &Image, at: [u32; 4]) -> Option<usize> {
    img.index(0, at[3], 0, [at[0], at[1], at[2]])
}

/// Each `ulong` read joins R (the low word) and G of its `RG32` texel into `(v, 0, 0, 1)`, and
/// `(0, 0, 0, 1)` outside the texture on every axis (Metal's lanes, measured); each write stores
/// lane 0's low word in R and its high word in G at the texel, and nothing outside it.
#[test]
fn ulong_reads_join_the_two_words_and_writes_split_them() {
    let bc = engine_fixture("unk_ulong_rw");
    let (mut ran, mut gaps) = (0, Vec::new());
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "unk_ulong_rw", &stem, &p) else {
            gaps.push(stem);
            continue;
        };
        let mut images = Vec::new();
        for (s, shape) in shapes().iter().enumerate() {
            let s = s as u32;
            let mut img = Image::new(texture_slot(s), shape.extent, shape.layers, 1, 1);
            for (n, t) in img.texels.iter_mut().enumerate() {
                *t = texel(s, n as u32).0;
            }
            img.robust = robust(&p, s == 5);
            images.push(img);
        }
        let lanes = 12;
        let res = resources(&plan, 6 * 32 * lanes as usize);
        let (out, after) = run_both(&plan, &m, &res, &images, lanes);
        let mut written = vec![Vec::new(); 6];
        for t in 0..lanes {
            for (s, shape) in shapes().iter().enumerate() {
                let at = (shape.at)(t);
                let got = &out[4 * (6 * t as usize + s)..][..4];
                let k = 0xF00D_0000_C0DE_0000u64 + u64::from(t);
                match index(&images[s], at) {
                    Some(n) => {
                        let v = texel(s as u32, n as u32).1;
                        assert_eq!(got, [v, 0, 0, 1], "{stem} slot {s} lane {t} {at:?}");
                        let w = v ^ k;
                        let stored = after[s].texels[n];
                        assert_eq!(
                            [stored[0], stored[1]],
                            [w as u32, (w >> 32) as u32],
                            "{stem} slot {s} lane {t}: written"
                        );
                        written[s].push(n);
                    }
                    None => assert_eq!(got, [0, 0, 0, 1], "{stem} slot {s} lane {t} {at:?}"),
                }
            }
        }
        for (s, img) in after.iter().enumerate() {
            for (n, t) in img.texels.iter().enumerate() {
                if !written[s].contains(&n) {
                    assert_eq!(*t, texel(s as u32, n as u32).0, "{stem} slot {s} texel {n}");
                }
            }
        }
        ran += 1;
    }
    // Only `runtime-floor` (six storage images, four allowed; no declared `Rg32ui` and no
    // formatless access) refuses it.
    assert!(ran > 0, "ran {ran}, device gaps {gaps:?}");
    assert!(gaps.iter().all(|g| g == "runtime-floor"), "{gaps:?}");
}

/// A sample-access `ulong` read is a fetch of the sampled `RG32` view, a read-access one at
/// 16-bit coordinates the same, and a write-access write stores the sum's two words: in bounds
/// for threads 0 to 15, out of bounds (rows 2 and 3) from thread 16 on.
#[test]
fn ulong_sampled_reads_and_write_only_writes() {
    let bc = engine_fixture("unk_ulong_rw");
    let mut ran = 0;
    for (stem, p) in profiles() {
        let Some((plan, m)) = module(&bc, "unk_ulong_access", &stem, &p) else {
            continue;
        };
        let mut images = Vec::new();
        for (s, extent) in [[8, 2, 1], [8, 2, 1], [8, 2, 1]].into_iter().enumerate() {
            let s = s as u32;
            let mut img = Image::new(texture_slot(s), extent, 1, 1, 1);
            for (n, t) in img.texels.iter_mut().enumerate() {
                *t = texel(s, n as u32).0;
            }
            img.robust = robust(&p, false);
            images.push(img);
        }
        let lanes = 20;
        let res = resources(&plan, 2 * 32 * lanes as usize);
        let (out, after) = run_both(&plan, &m, &res, &images, lanes);
        for t in 0..lanes {
            let n = (t & 7) + 8 * ((t >> 3) & 1);
            let at = 4 * 2 * t as usize;
            if t < 16 {
                let (vs, vr) = (texel(0, n).1, texel(1, n).1);
                assert_eq!(out[at..at + 4], [vs, 0, 0, 1], "{stem} lane {t} sampled");
                assert_eq!(out[at + 4..at + 8], [vr, 0, 0, 1], "{stem} lane {t} read");
                let w = vs.wrapping_add(vr);
                let stored = after[2].texels[n as usize];
                assert_eq!(
                    [stored[0], stored[1]],
                    [w as u32, (w >> 32) as u32],
                    "{stem} lane {t}"
                );
            } else {
                assert_eq!(out[at..at + 8], [0, 0, 0, 1, 0, 0, 0, 1], "{stem} lane {t}");
            }
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// The instructions of a SPIR-V module: opcode and its words.
fn insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    for inst in spirv_insts(words) {
        out.push(((inst[0] & 0xFFFF) as u16, inst));
    }
    out
}

/// Every `ulong` slot's interface states the `ulong` texel, every image is a 32-bit unsigned one
/// (a storage image declared `Rg32ui`, or formatless on a profile without
/// `shaderStorageImageExtendedFormats`), and no module needs a 64-bit image.
#[test]
fn ulong_slots_are_rg32_images_of_ulong_texels() {
    let bc = engine_fixture("unk_ulong_rw");
    let mut compiled = 0;
    for (stem, p) in profiles() {
        for (entry, storage) in [("unk_ulong_rw", 6), ("unk_ulong_access", 1)] {
            let a = match compile(&bc, entry, &p) {
                Ok(a) => a,
                Err(Error::Unsupported(u)) if matches!(u.needs, Needs::AnyOf(_)) => continue,
                Err(e) => panic!("{stem}: {entry}: {e}"),
            };
            compiled += 1;
            let textures: Vec<SampledType> = a
                .interface
                .slots
                .iter()
                .filter(|(slot, _)| slot.class == SlotClass::Texture)
                .map(|(_, i)| match i {
                    SlotInterface::Texture(t) => t.sampled_type,
                    other => panic!("{stem}: {other:?}"),
                })
                .collect();
            assert!(!textures.is_empty(), "{stem}: {entry}");
            assert!(
                textures.iter().all(|&t| t == SampledType::Uint64),
                "{stem}: {entry}: {textures:?}"
            );
            let words = &a.module.words;
            let ints: BTreeMap<u32, (u32, u32)> = insts(words)
                .into_iter()
                .filter(|(o, _)| *o == OP_TYPE_INT)
                .map(|(_, w)| (w[1], (w[2], w[3])))
                .collect();
            let images: Vec<&[u32]> = insts(words)
                .into_iter()
                .filter(|(o, _)| *o == OP_TYPE_IMAGE)
                .map(|(_, w)| w)
                .collect();
            for w in &images {
                assert_eq!(ints.get(&w[2]), Some(&(32, 0)), "{stem}: {entry}: {w:?}");
            }
            // A storage image (`Sampled` 2) is declared `Rg32ui` where the profile has
            // `shaderStorageImageExtendedFormats`, otherwise without a format.
            let declared = if p.fields().images.storage_extended_formats {
                FORMAT_RG32UI
            } else {
                FORMAT_UNKNOWN
            };
            let stores: Vec<u32> = images.iter().filter(|w| w[7] == 2).map(|w| w[8]).collect();
            assert_eq!(
                stores,
                vec![declared; storage],
                "{stem}: {entry}: {images:?}"
            );
            assert!(
                !insts(words)
                    .into_iter()
                    .any(|(o, w)| o == OP_CAPABILITY && w[1] == CAPABILITY_INT64_IMAGE),
                "{stem}: {entry}"
            );
        }
    }
    assert!(compiled > 0);
}

/// Profiles of four drivers with `shaderImageInt64Atomics`.
const WHOLE: [&str; 4] = [
    "amd-780m-radv",
    "intel-irisxe-anv",
    "nvidia-rtx50-linux",
    "lavapipe",
];

/// The owned fixture `forms/word_texels`, assembled.
fn word_texels() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("../forms/word_texels.ll"))
}

/// The declared format of each storage image type of `words`, with the width of its sampled type.
fn storage_images(words: &[u32]) -> Vec<(u32, u32)> {
    let ints: BTreeMap<u32, u32> = insts(words)
        .into_iter()
        .filter(|(o, _)| *o == OP_TYPE_INT)
        .map(|(_, w)| (w[1], w[2]))
        .collect();
    let mut out = Vec::new();
    for (o, w) in insts(words) {
        if o == OP_TYPE_IMAGE && w[7] == 2 {
            out.push((w[8], ints.get(&w[2]).copied().unwrap_or(0)));
        }
    }
    out
}

/// Whether `words` declares the capability of 64-bit images.
fn whole_images(words: &[u32]) -> bool {
    insts(words)
        .iter()
        .any(|(o, w)| *o == OP_CAPABILITY && w[1] == CAPABILITY_INT64_IMAGE)
}

/// How often `a` pushes `field`.
fn pushed(a: &FunctionArtifact, field: impl Fn(PushField) -> bool) -> usize {
    let fields = a.interface.push.fields.iter();
    fields.filter(|f| field(f.field)).count()
}

/// Whether `result` is `Unsupported{ImageAtomics}` that names `feature`.
fn names<T>(result: Result<T, Error>, feature: VkFeature) -> bool {
    let named = vec![vec![Capability::Feature(feature)]];
    matches!(result, Err(Error::Unsupported(u))
        if u.feature == Feature::ImageAtomics && u.needs == Needs::AnyOf(named.clone()))
}

/// `atomic_max` and `atomic_min` of a `ulong` texture (1D, 1D array, 2D at 16-bit coordinates, 2D
/// array, 3D) are each one 64-bit atomic of an `R64ui` image, and a texture buffer's one of its
/// memory. In a function that updates one texture and reads and writes another, the first alone is
/// an image of 64-bit texels.
#[test]
fn a_ulong_texel_is_updated_by_one_64_bit_atomic() {
    let bc = engine_fixture("unk_ulong_atomics");
    for stem in WHOLE {
        let p = profile(stem).expect("profile");
        for (entry, whole, others, atomics) in [
            ("unk_ulong_atomics", 5, None, [6, 6]),
            ("unk_ulong_atomic_rw", 1, Some(1), [1, 0]),
        ] {
            let what = format!("{stem}: {entry}");
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let words = &a.module.words;
            let images = storage_images(words);
            let (wide, narrow): (Vec<_>, Vec<_>) =
                (images.iter()).partition(|&&i| i == (FORMAT_R64UI, 64));
            assert_eq!(wide.len(), whole, "{what}: {images:?}");
            assert!(narrow.iter().all(|&&(_, width)| width == 32), "{what}");
            if let Some(others) = others {
                assert_eq!(narrow.len(), others, "{what}: {images:?}");
            }
            assert!(whole_images(words), "{what}");
            let made = [Op::AtomicUMax, Op::AtomicUMin].map(|op| count_op(words, op));
            assert_eq!(made, atomics, "{what}");
            assert!(
                (a.requirements.features).contains(&VkFeature::ShaderImageInt64Atomics),
                "{what}"
            );
            let runs = pushed(&a, |f| matches!(f, PushField::TextureWordBase(_)));
            assert_eq!(runs, whole, "{what}");
        }
    }
}

/// A device without `shaderImageInt64Atomics` refuses the update of a `ulong` texture by that name,
/// and one without `shaderBufferInt64Atomics` that of a `ulong` texture buffer.
#[test]
fn a_ulong_texel_s_update_names_the_feature_it_lacks() {
    let image = VkFeature::ShaderImageInt64Atomics;
    let buffer = VkFeature::ShaderBufferInt64Atomics;
    let bc = word_texels();
    let less = profile_without("lavapipe", &[image]).expect("profile");
    for entry in ["wt_race", "wt_race_least", "wt_race_slices", "wt_held"] {
        assert!(names(compile(&bc, entry, &less), image), "{entry}");
    }
    compile(&bc, "wt_line", &less).expect("a texture buffer asks nothing of an image");
    let less = profile_without("lavapipe", &[buffer]).expect("profile");
    assert!(names(compile(&bc, "wt_line", &less), buffer));
    compile(&bc, "wt_race", &less).expect("an image asks nothing of a buffer");
}

/// A `ulong` texture buffer a function updates is its memory alone: no access of it takes a texel
/// buffer, its address and width are pushed once, and no image is of 64-bit texels.
#[test]
fn an_updated_ulong_texture_buffer_is_its_memory() {
    let bc = word_texels();
    for stem in WHOLE {
        let p = profile(stem).expect("profile");
        let a = compile(&bc, "wt_line", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let words = &a.module.words;
        assert!(!whole_images(words), "{stem}");
        for op in [Op::ImageRead, Op::ImageWrite, Op::ImageTexelPointer] {
            assert_eq!(count_op(words, op), 0, "{stem}: {op:?}");
        }
        let made = [
            Op::AtomicUMax,
            Op::AtomicUMin,
            Op::AtomicLoad,
            Op::AtomicStore,
        ]
        .map(|op| count_op(words, op));
        assert_eq!(made, [1, 1, 2, 1], "{stem}");
        let field = |f| matches!(f, PushField::TexelBufferMemory(_));
        assert_eq!(pushed(&a, field), 1, "{stem}");
    }
}

/// An argument buffer's `ulong` textures, some of them updated: the table of the 64-bit views is
/// pushed once beside that of the levels, and both the 64-bit images and the textures' own are
/// bound, the second for a texture made for no atomic.
#[test]
fn an_argument_buffer_s_ulong_textures_are_updated() {
    let bc = word_texels();
    for stem in WHOLE {
        let p = profile(stem).expect("profile");
        let a = compile(&bc, "wt_held", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (table, words) =
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        for field in [PushField::HandleWords, PushField::HandleLevels] {
            assert_eq!(pushed(&a, |f| f == field), 1, "{stem}: {field:?}");
        }
        assert!(whole_images(&words), "{stem}");
        let types: Vec<SampledType> = (table.bindings.keys())
            .filter_map(|k| match k.kind {
                ResourceKind::Heap(HandleClass::Image(c)) => Some(c.sampled_type),
                _ => None,
            })
            .collect();
        assert!(types.contains(&SampledType::Uint64), "{stem}: {types:?}");
        assert!(types.contains(&SampledType::Uint), "{stem}: {types:?}");
    }
}

/// The update of an argument buffer's `ulong` texture buffer has no form: `Unsupported{ImageAtomics}`,
/// not implemented.
#[test]
fn an_argument_buffer_s_ulong_texture_buffer_is_not_updated() {
    let bc = word_texels();
    for stem in WHOLE {
        let p = profile(stem).expect("profile");
        match compile(&bc, "wt_held_line", &p) {
            Err(Error::Unsupported(u)) => assert_eq!(
                (&u.feature, &u.needs),
                (&Feature::ImageAtomics, &Needs::NotImplemented),
                "{stem}"
            ),
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}
