//! Apple's extended-range formats read and written as Metal reads and writes them: under a slot's
//! `extended_range` variant the function declares the slot of its raw unsigned texels and decodes
//! and encodes Metal's values in the shader.
//!
//! - On the CPU interpreter, a read of every code of each of the four formats, through a sampled
//!   and a storage slot, with a `float` and a `half` result, is Metal's value bit for bit (the
//!   measured rule of `metal::format::ExtendedRange`), and writing it back stores Metal's raw
//!   texel: the same codes, the bits Metal does not read written as Metal writes them, and alpha
//!   clamped to its codes.
//! - A read outside the texture is Metal's zero texel, alpha the format's (measured), on a profile
//!   whose device robustness would return the raw zero.
//! - `ARGB8Unorm`'s storage slot rotates its bytes in the shader (`RotateArgb`), and a half-float
//!   storage slot leaves each written `float` to the device's conversion, noting where it is not
//!   measured to be Metal's.
//! - The binder joins a slot bound in an extended-range format to the plan's variant, the
//!   variant's plan states the same key, and it views the image in the raw format.
//! - A sample of such a slot's texture is refused under the one form, its mip filters' included
//!   (`levels`); `samples` builds the sample kernels the other modules compile.
//! - A two-plane 3D texture reads its first texel, writes its first slice and answers Metal's
//!   depth and level count (`planes_volumes`).
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::{Budget, SPIRV_WORDS};
use crate::device::{Device, DeviceDescription};
use crate::error::Feature;
use crate::library::{FunctionConstantValues, Library};
use crate::lower::select::{LowerInputs, Plan};
use crate::metal::format::ExtendedRange;
use crate::metal::{self, PixelFormat};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::lower_inputs::{StorageImageChoice, StorageImageClass};
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SlotClass, SlotRef};
use crate::pipeline::sym::{SpecKey, Stage};
use crate::pipeline::testing::{
    link_and_validate, llvm_assemble, meter, profile, typed_module_with, AssembleError,
};
use crate::pipeline::FunctionDescriptor;
use crate::pipeline::StageSource;
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Order, Resources};
use crate::spirv::ir::TypedModule;
use crate::tests::identity_harness;

mod bicubic;
mod blended_pipelines;
mod heap;
mod levels;
mod samples;
mod targets;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// The texture's side: 32 x 32 texels, one per code.
const SIDE: u32 = 32;

const SOURCE: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

const TARGET: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 1,
};

/// Every extended-range form: the one-plane formats and the two-plane ones, and their `_sRGB`
/// twins.
const FORMS: [ExtendedRange; 6] = [
    ExtendedRange::Bgr10 { srgb: false },
    ExtendedRange::Bgr10 { srgb: true },
    ExtendedRange::Bgra10 { srgb: false },
    ExtendedRange::Bgra10 { srgb: true },
    ExtendedRange::Planes { srgb: false },
    ExtendedRange::Planes { srgb: true },
];

/// Bitcode of the module `body` (after the AIR header), or `None` without `llvm-as`.
fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-extended-range-{}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
        name.replace(' ', "-")
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{body}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(x) => Some(x),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("{name}: {why}"),
    }
}

/// How the kernel reaches slot 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// `texture2d<T, access::read_write>`: a storage image.
    ReadWrite,
}

/// A kernel reading slot 0 (`half` texels, or `float`) at its thread's texel `gid` moved `dx`
/// texels right (a 32 x 32 grid), storing the texel to `out[gid.x + 32 gid.y]` (buffer 0) and
/// writing it to `texture2d<T, access::write>` slot 1 at `gid`.
fn kernel(source: Source, half: bool, dx: u32) -> String {
    let (texel, vec4, size, out_ty, suffix) = if half {
        ("half", "<4 x half>", 8, "half4", "v4f16")
    } else {
        ("float", "<4 x float>", 16, "float4", "v4f32")
    };
    let (access, code) = match source {
        Source::ReadWrite => ("read_write", 3),
    };
    format!(
        r#"define void @k(ptr addrspace(1) %t, ptr addrspace(1) %w, ptr addrspace(1) %out, <2 x i32> %gid) {{
  %x = extractelement <2 x i32> %gid, i64 0
  %y = extractelement <2 x i32> %gid, i64 1
  %row = shl i32 %y, 5
  %n = add i32 %x, %row
  %i = zext i32 %n to i64
  %rx = add i32 %x, {dx}
  %at = insertelement <2 x i32> %gid, i32 %rx, i64 0
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %r = call {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 {code})
  %v = extractvalue {{ {vec4}, i8 }} %r, 0
  call void @air.write_texture_2d.{suffix}(ptr addrspace(1) %w, <2 x i32> %gid, {vec4} %v, i32 0, i32 2)
  %q = getelementptr inbounds {vec4}, ptr addrspace(1) %out, i64 %i
  store {vec4} %v, ptr addrspace(1) %q, align {size}
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.{suffix}(ptr addrspace(1), <2 x i32>, {vec4}, i32, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{access}", !"air.arg_type_name", !"texture2d<{texel}, {access}>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<{texel}, write>", !"air.arg_name", !"w"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 {size}, !"air.arg_type_align_size", i32 {size}, !"air.arg_type_name", !"{out_ty}", !"air.arg_name", !"out"}}
!6 = !{{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}}
"#
    )
}

/// The profiles the extended-range tests compile for: the site code's (lavapipe, MoltenVK) and a
/// routine's (the RTX 5080 Laptop GPU, whose driver keeps a `DontInline` call a call).
fn profiles() -> Vec<(&'static str, crate::device::profile::DeviceProfile)> {
    ["lavapipe", "moltenvk-m3", "nvidia-rtx5080-laptop"]
        .into_iter()
        .map(|stem| (stem, profile(stem).expect("profile")))
        .collect()
}

/// Compile the kernel `bc` under `inputs` on `p` and validate the linked module.
fn validate(
    bc: &[u8],
    inputs: &LowerInputs,
    p: &crate::device::profile::DeviceProfile,
    what: &str,
) {
    validate_entry(bc, "k", inputs, p, what);
}

/// [`validate`] of the kernel `entry` of `bc`: its artifact.
fn validate_entry(
    bc: &[u8],
    entry: &str,
    inputs: &LowerInputs,
    p: &crate::device::profile::DeviceProfile,
    what: &str,
) -> std::sync::Arc<crate::library::FunctionArtifact> {
    let consts = FunctionConstantValues::defaults();
    let entry = EntryRef::Name(entry);
    let a = compile_bitcode(bc, entry, &consts, p, inputs, &mut meter(), SPIRV_WORDS)
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
    a
}

// ---- The reference ----------------------------------------------------------------------------

/// The image of slot `index` of `kind`'s texels.
fn image(index: u32, texels: impl Fn(u32) -> [u32; 4]) -> Image {
    let slot = ResourceSlot {
        stage: Stage::Kernel,
        kind: crate::spirv::testing::heap_image(),
        index,
    };
    let mut img = Image::new(slot, [SIDE, SIDE, 1], 1, 1, 1);
    for n in 0..SIDE * SIDE {
        let at = img.index(0, 0, 0, [n % SIDE, n / SIDE, 0]).expect("texel");
        img.texels[at] = texels(n);
    }
    img
}

/// Resources of a dispatch of one-thread threadgroups over the grid, `out` sized for `bytes` per
/// texel, with `spec`'s specializations.
fn resources(plan: &Plan, bytes: usize, spec: &[(SpecKey, u64)]) -> Resources {
    let mut map = BTreeMap::new();
    map.extend(crate::pipeline::threadgroup_constants([1, 1, 1]));
    map.extend(spec.iter().copied());
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        match (f.field, f.loc) {
            (PushField::SlotBindOffset(_) | PushField::DispatchRegion, PushLoc::Push { .. }) => {}
            // Filled for the images placed (`identity_harness::bind`).
            (field, _) if identity_harness::fills(field) => {}
            other => panic!("unexpected push field {other:?}"),
        }
    }
    let out = Buffer {
        slot: Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index: 0,
        }),
        address: None,
        bytes: vec![0xab; bytes * (SIDE * SIDE) as usize],
    };
    Resources {
        buffers: vec![out],
        push,
        spec: map,
    }
}

/// `m` over the grid with `images` placed as `plan` reaches their slots, each resource ID carrying
/// the word `word` gives its slot, in both scheduling orders, which must agree: `out` and the
/// images.
fn run(
    plan: &Plan,
    m: &TypedModule,
    res: &Resources,
    images: &[Image],
    word: impl Fn(u32) -> u32,
) -> (Vec<u8>, Vec<Image>) {
    let placed = identity_harness::place(plan, images);
    let res = placed.bind(m, res.clone(), word);
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [SIDE, SIDE, 1],
            order,
            ..Config::default()
        };
        let (o, imgs) = run_with_images(m, &cfg, res.clone(), placed.images.clone())
            .unwrap_or_else(|e| panic!("interpreter: {e:?}"));
        outs.push((
            o.buffers.into_iter().next().expect("out"),
            placed.unplace(imgs),
        ));
    }
    let second = outs.pop().expect("second");
    let first = outs.pop().expect("first");
    assert_eq!(first.0, second.0, "the scheduling orders disagree");
    first
}

/// The texels of the image of texture slot `index` among `images`.
fn texels_of(images: &[Image], index: u32) -> &[[u32; 4]] {
    &images
        .iter()
        .find(|i| i.slot.index == index)
        .expect("image")
        .texels
}

/// A half-float storage slot, formatless (the identity domains' storage element, on every profile
/// with storage reads without a format), writes each `float` channel as computed, the device's conversion rounding it and storing its NaN, on every profile: the
/// rounding is the device's own (`PrecisionNote::DeviceColorConversion`) and so is the NaN
/// (`PrecisionNote::DeviceNanEncoding`); a formatless slot's notes hold under the format bound
/// there (`tests::engine_half_storage_notes`). A formatless slot may also reach a packed small
/// float image, whose NaN is the device's (noted too), or a normalized one, whose conversion is the
/// device's (noted too). The held lanes cover every tie between neighbouring halves and its
/// neighbours, past the largest, the infinities and NaNs.
#[test]
fn half_float_storage_slots_leave_their_writes_to_the_device() {
    use crate::pipeline::artifact::PrecisionNote;
    let Some(bc) = assemble("halves", &kernel(Source::ReadWrite, false, 0)) else {
        return;
    };
    // Lane `c` of texel `n`: a tie between neighbouring halves (or its neighbour), or a special.
    let value = |n: u32, c: u32| -> u32 {
        let k = 4 * n + c;
        let specials = [
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0xffc0_0001,
            0x477f_f000,
            0x477f_efff,
            0x4780_0000,
            0xc77f_f001,
        ];
        if (k as usize) < specials.len() {
            return specials[k as usize];
        }
        let h = ((k * 37) & 0x7bfe) as u16;
        let mid = (f64::from(half_value(h)) + f64::from(half_value(h + 1))) / 2.0;
        let sign = if k & 1 == 1 { 0x8000_0000 } else { 0 };
        let tie = (mid as f32).to_bits();
        sign | match k % 3 {
            0 => tie - 1,
            1 => tie,
            _ => tie + 1,
        }
    };
    let held = move |n: u32| -> [u32; 4] { [0, 1, 2, 3].map(|c| value(n, c)) };
    let class = StorageImageClass::Identity;
    {
        let choice = StorageImageChoice {
            numeric: Some(crate::pipeline::sym::SampledType::Float),
            ..StorageImageChoice::new(crate::vk::Format::UNDEFINED, class)
        };
        let mut i = LowerInputs::new();
        i.storage_images.insert(TARGET, choice);
        let anv = "intel-irisxe-rplp-anv";
        let anv = (anv, profile(anv).expect("profile"));
        for (stem, p) in profiles().into_iter().chain([anv]) {
            // The kernel reads both textures, which a device without formatless reads refuses
            // (`IdentityCause::StorageTextureFormat`).
            if !p.fields().images.storage_read_without_format {
                continue;
            }
            let what = format!("{stem} {:?}", choice.vk_format);
            let (plan, m) =
                typed_module_with(&bc, "k", &p, &i).unwrap_or_else(|e| panic!("{what}: {e}"));
            validate(&bc, &i, &p, &what);
            let images = [image(0, held), image(1, |_| [0; 4])];
            // Source `RGBA32Float`, target `RGBA16Float`: four-channel words.
            let word = |t: u32| {
                identity_harness::word(match t {
                    0 => PixelFormat::RGBA32Float,
                    _ => PixelFormat::RGBA16Float,
                })
            };
            let (_, images) = run(&plan, &m, &resources(&plan, 16, &[]), &images, word);
            let target = texels_of(&images, 1);
            let layout = image(1, |_| [0; 4]);
            for n in 0..SIDE * SIDE {
                let at = layout
                    .index(0, 0, 0, [n % SIDE, n / SIDE, 0])
                    .expect("texel");
                assert_eq!(target[at], held(n), "{what}: texel {n}");
            }
            let a = compile_bitcode(
                &bc,
                EntryRef::Name("k"),
                &FunctionConstantValues::defaults(),
                &p,
                &i,
                &mut meter(),
                SPIRV_WORDS,
            )
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            for note in [
                PrecisionNote::DeviceColorConversion,
                PrecisionNote::DeviceNanEncoding,
            ] {
                assert!(a.precision.contains(&note), "{what}: {:?}", a.precision);
            }
        }
    }
}

/// The value of a `half`'s bits (not a NaN).
fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f64::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => fraction * 2f64.powi(-24),
        0x1f => f64::INFINITY,
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    };
    (sign * magnitude) as f32
}
