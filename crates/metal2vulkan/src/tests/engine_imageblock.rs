//! Kernel imageblocks through workgroup staging, end to end on the CPU interpreter.
//!
//! A kernel's explicit imageblock is the threadgroup arena's last region, `width x height` cells
//! of `air.imageblock_data_size` bytes whose extent is specialized (`SpecKey::ImageblockWidth`,
//! `SpecKey::ImageblockHeight`); slice writes copy one field of a block of cells to a texture.
//! Every kernel here stages values that name their own cell, so a wrong cell stride, row stride,
//! field offset, extent, or overlap with the threadgroup regions lands a value that exists
//! nowhere else. Each kernel runs on every committed profile that compiles it without runtime
//! inputs, in both scheduling orders; the interpreter traps any read of threadgroup memory nobody
//! wrote and any access outside an image.
//!
//! - The authored compute-imageblock fixtures (`validation/fixtures/public/`): one cell; a tile
//!   twice the threadgroup; texture-array slices at a layer, the second plane at a nonzero field.
//!   `kernel_imageblock_full_tile_planes` and `kernel_imageblock_tile_to_texture_array` stage a
//!   `half` plane beside two bytes of cell padding nothing writes: a leaf load reads its whole word
//!   (`memory::leaf`), which the interpreter's per-byte poison traps although the padding's bits
//!   are discarded, so they are exercised by the authored GPU cases instead.
//! - An integer slice names no signedness: its class is the numeric type of the format bound at
//!   the slot, the slot's storage-format input on every profile, which a formatless choice keeps
//!   and the consumer then keys; with a signed format, it is written signed.

use std::collections::BTreeMap;

use crate::device::profile::DeviceProfile;
use crate::error::{Cause, Error, Feature, ImageblockCause, Needs};
use crate::lower::select::LowerInputs;
use crate::lower::select::Plan;
use crate::metal::format::storage_image_choice;
use crate::metal::PixelFormat;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::lower_inputs::StorageImageClass;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
use crate::pipeline::testing::{
    engine_dir, fixtures_dir, le_words, llvm_assemble, texture_ref, texture_slot, typed_module,
    typed_module_with, Scratch,
};
use crate::spirv::interp::{run_with_images, Buffer, Config, Image, Order, Resources};
use crate::spirv::ir::TypedModule;
use crate::spirv::testing::{committed_profiles, refuses_threadgroup_memory};
use crate::tests::identity_harness;

fn assemble(path: std::path::PathBuf) -> Vec<u8> {
    llvm_assemble(&path)
}

fn owned() -> Vec<u8> {
    assemble(engine_dir().join("kernel_imageblock_staging.ll"))
}

fn authored(stem: &str) -> Vec<u8> {
    assemble(fixtures_dir().join(format!("{stem}.ll")))
}

/// The module of `entry` on `p`, or `None` when `p` needs a runtime input for it or takes no
/// threadgroup memory.
fn module(bc: &[u8], entry: &str, stem: &str, p: &DeviceProfile) -> Option<(Plan, TypedModule)> {
    match typed_module(bc, entry, p) {
        Ok(m) => Some(m),
        Err(Error::NeedsInput(_)) => None,
        Err(e) if refuses_threadgroup_memory(&e, p) => None,
        Err(e) => panic!("{stem}: {entry}: {e}"),
    }
}

/// One dispatch of one threadgroup of `local` threads with an imageblock of `block` cells.
struct Dispatch<'a> {
    local: [u32; 2],
    block: [u32; 2],
    /// `[[buffer(i)]]` holds `buffers[i]`.
    buffers: &'a [Vec<u8>],
    /// `(n, bytes)` of each `[[threadgroup(n)]]` length.
    threadgroup: &'a [(u32, u64)],
}

/// Run `m` in both scheduling orders (which must agree): the buffers and images after. Each image's
/// texture is of a four-channel `float` format.
fn run(
    plan: &Plan,
    m: &TypedModule,
    d: &Dispatch<'_>,
    images: &[Image],
) -> (Vec<Vec<u8>>, Vec<Image>) {
    run_over(plan, m, d, (images, PixelFormat::RGBA32Float))
}

/// [`run`], each image's texture of `format`.
fn run_over(
    plan: &Plan,
    m: &TypedModule,
    d: &Dispatch<'_>,
    (images, format): (&[Image], PixelFormat),
) -> (Vec<Vec<u8>>, Vec<Image>) {
    assert!(
        plan.facts
            .iter()
            .any(|f| matches!(f, RuntimeFact::ImageblockSize { .. })),
        "the plan depends on the imageblock size"
    );
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([
        d.local[0], d.local[1], 1,
    ]));
    spec.insert(SpecKey::ImageblockWidth, u64::from(d.block[0]));
    spec.insert(SpecKey::ImageblockHeight, u64::from(d.block[1]));
    for &(n, len) in d.threadgroup {
        spec.insert(SpecKey::TgLength(n), len);
    }
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        match (f.field, f.loc) {
            (PushField::TextureIntegerChannels(_), PushLoc::Push { offset }) => {
                let word = crate::metal::format::integer_channels_word(format);
                push[offset as usize..][..4].copy_from_slice(&word.to_le_bytes());
            }
            // One region, every buffer bound at its start.
            (PushField::SlotBindOffset(_) | PushField::DispatchRegion, PushLoc::Push { .. }) => {}
            // Filled for the images placed (`identity_harness::bind`).
            (field, _) if identity_harness::fills(field) => {}
            other => panic!("unexpected push field {other:?}"),
        }
    }
    let buffers: Vec<Buffer> = d
        .buffers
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
    let res = Resources {
        buffers,
        push,
        spec,
    };
    // Each texture placed as the plan reaches its slot, its resource ID carrying its format's word.
    let placed = identity_harness::place(plan, images);
    let res = placed.bind(m, res, |_| identity_harness::word(format));
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            order,
            ..Config::default()
        };
        let (o, imgs) = run_with_images(m, &cfg, res.clone(), placed.images.clone()).expect("run");
        outs.push((o.buffers, placed.unplace(imgs)));
    }
    assert_eq!(outs[0], outs[1], "scheduling orders disagree");
    outs.swap_remove(0)
}

pub(super) fn fl(x: f32) -> u32 {
    x.to_bits()
}

/// A texel the kernels never write: every test checks the texels outside a block keep it.
pub(super) const POISON: [u32; 4] = [0xDEAD_0001, 0xDEAD_0002, 0xDEAD_0003, 0xDEAD_0004];

pub(super) fn poisoned(slot: u32, extent: [u32; 2], layers: u32) -> Image {
    let mut img = Image::new(texture_slot(slot), [extent[0], extent[1], 1], layers, 1, 1);
    img.texels.fill(POISON);
    img
}

pub(super) fn texel(img: &Image, layer: u32, x: u32, y: u32) -> [u32; 4] {
    img.texels[img.index(0, layer, 0, [x, y, 0]).expect("texel")]
}

/// Neighbour reads across the imageblock barrier, and the extent the queries answer, for a 4x3
/// imageblock.
#[test]
fn imageblock_cells_are_shared_across_the_threadgroup() {
    let bc = owned();
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "imageblock_neighbours", &stem, &p) else {
            continue;
        };
        let (w, h) = (4u32, 3u32);
        let d = Dispatch {
            local: [w, h],
            block: [w, h],
            buffers: &[vec![0; (w * h * 16) as usize]],
            threadgroup: &[],
        };
        let (bufs, _) = run(&plan, &m, &d, &[]);
        let out = le_words(&bufs[0]);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let nx = (x + 1) % w;
                let want = [fl(nx as f32 + 100.0 * y as f32), nx | (y << 16), w, h];
                assert_eq!(out[4 * i..4 * i + 4], want, "{stem} ({x}, {y})");
            }
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// The imageblock follows the `[[threadgroup(0)]]` region: neither overwrites the other.
#[test]
fn imageblock_follows_the_threadgroup_regions() {
    let bc = owned();
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "imageblock_after_threadgroup", &stem, &p) else {
            continue;
        };
        let (w, h) = (4u32, 4u32);
        let n = w * h;
        let d = Dispatch {
            local: [w, h],
            block: [w, h],
            buffers: &[vec![0; (n * 4) as usize]],
            threadgroup: &[(0, u64::from(n) * 4)],
        };
        let (bufs, _) = run(&plan, &m, &d, &[]);
        let out = le_words(&bufs[0]);
        for i in 0..n {
            let j = (i + 1) % n;
            assert_eq!(out[i as usize], 3 * j + 1 + 1000 * j, "{stem} thread {i}");
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// A sized 3x2 block of `half2` planes at field offset 4, written at (1, 1): the first two lanes
/// carry the plane, the others 0, and every texel outside the block keeps its poison.
#[test]
fn a_sized_two_lane_slice_walks_the_cell_stride() {
    let bc = owned();
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "imageblock_sized_slice", &stem, &p) else {
            continue;
        };
        let d = Dispatch {
            local: [4, 4],
            block: [4, 4],
            buffers: &[],
            threadgroup: &[],
        };
        let (_, imgs) = run(&plan, &m, &d, &[poisoned(0, [6, 5], 1)]);
        for y in 0..5 {
            for x in 0..6 {
                let want = if (1..4).contains(&x) && (1..3).contains(&y) {
                    let (cx, cy) = (x - 1, y - 1);
                    [fl(cx as f32), fl(cy as f32 * 0.5), 0, 0]
                } else {
                    POISON
                };
                assert_eq!(texel(&imgs[0], 0, x, y), want, "{stem} ({x}, {y})");
            }
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// `kernel_imageblock_word`: one thread stores 42 in its cell and reads it back.
#[test]
fn one_cell_reads_back_its_store() {
    let bc = authored("kernel_imageblock_word");
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "imageblock_word", &stem, &p) else {
            continue;
        };
        let d = Dispatch {
            local: [1, 1],
            block: [1, 1],
            buffers: &[vec![0; 4]],
            threadgroup: &[],
        };
        let (bufs, _) = run(&plan, &m, &d, &[]);
        assert_eq!(le_words(&bufs[0]), [42], "{stem}");
        ran += 1;
    }
    assert!(ran > 0);
}

/// A synthetic kernel whose imageblock cell is `data_size` bytes aligned to 4: each thread stores
/// a word naming its cell at offset 0 and a `ushort` at offset 4 (the two bytes after it are
/// padding, which the interpreter traps a read of, so the `ushort` is not read back), then,
/// after the imageblock barrier, reports its right-hand neighbour's word (wrapping at the
/// threadgroup's width):
///     out[i] = 1000 + j, j = y * W + (x + 1) % W
fn odd_stride_kernel(data_size: u32) -> String {
    format!(
        r#"%"struct.metal::_imageblock_base" = type {{ ptr addrspace(4) }}

define void @odd_stride(%"struct.metal::_imageblock_base" %block, ptr addrspace(1) %out, <2 x i16> %lid, <2 x i16> %tg) {{
  %cell = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)
  %x = extractelement <2 x i16> %lid, i64 0
  %y = extractelement <2 x i16> %lid, i64 1
  %x32 = zext i16 %x to i32
  %y32 = zext i16 %y to i32
  %w16 = extractelement <2 x i16> %tg, i64 0
  %w = zext i16 %w16 to i32
  %row = mul i32 %y32, %w
  %i = add i32 %row, %x32
  %v = add i32 %i, 1000
  store i32 %v, ptr addrspace(4) %cell, align 4
  %tagp = getelementptr inbounds i8, ptr addrspace(4) %cell, i64 4
  %tag = trunc i32 %i to i16
  store i16 %tag, ptr addrspace(4) %tagp, align 2
  call void @air.wg.barrier(i32 8, i32 1)
  %x1 = add i32 %x32, 1
  %xn = urem i32 %x1, %w
  %xn16 = trunc i32 %xn to i16
  %pos = insertelement <2 x i16> %lid, i16 %xn16, i64 0
  %other = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %pos, i32 0, i16 0)
  %ov = load i32, ptr addrspace(4) %other, align 4
  %slot = zext i32 %i to i64
  %dst = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %slot
  store i32 %ov, ptr addrspace(1) %dst, align 4
  ret void
}}

declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare void @air.wg.barrier(i32, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @odd_stride, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !5, !6, !7}}
!3 = !{{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 {data_size}, !"air.struct_type_info", !4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"imageblock<Tagged, layout_explicit>", !"air.arg_name", !"block"}}
!4 = !{{i32 0, i32 4, i32 0, !"uint", !"value", i32 4, i32 2, i32 0, !"ushort", !"tag"}}
!5 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!6 = !{{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}}
!7 = !{{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"tg"}}
"#
    )
}

/// `odd_stride_kernel(8)` with its first cell pointer taken out of the imageblock parameter's own
/// value instead of from `air.imageblock_data`.
fn parameter_value_kernel() -> String {
    odd_stride_kernel(8).replace(
        "  %cell = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)\n",
        "  %cell = extractvalue %\"struct.metal::_imageblock_base\" %block, 0\n",
    )
}

/// Assemble `text` through a scratch file named after `name`, removed after.
fn assemble_text(name: &str, text: &str) -> Vec<u8> {
    let scratch = Scratch::new(&format!("m2v-imageblock-{name}"));
    let dir = scratch.path();
    let path = dir.join(format!("{name}.ll"));
    std::fs::write(&path, text).expect("write scratch .ll");
    assemble(path)
}

/// A cell stride is the data size rounded up to the imageblock's alignment: a 6-byte cell of
/// 4-byte alignment is 8 bytes apart (`RuntimeFact::ImageblockSize`), so every cell's word is as
/// aligned as the first's; a 6-byte stride would put every odd cell's word across two words, one
/// of them holding its left neighbour's `ushort`. A size that is already a multiple keeps its
/// stride.
#[test]
fn a_cell_stride_is_rounded_up_to_the_alignment() {
    let (odd, even) = (
        assemble_text("odd", &odd_stride_kernel(6)),
        assemble_text("even", &odd_stride_kernel(8)),
    );
    let (w, h) = (4u32, 3u32);
    let n = (w * h) as usize;
    let expected: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| y * w + (x + 1) % w))
        .map(|j| 1000 + j)
        .collect();
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for bc in [&odd, &even] {
            let Some((plan, m)) = module(bc, "odd_stride", &stem, &p) else {
                continue;
            };
            assert!(
                plan.facts
                    .contains(&RuntimeFact::ImageblockSize { cell_bytes: 8 }),
                "{stem}: {:?}",
                plan.facts
            );
            let d = Dispatch {
                local: [w, h],
                block: [w, h],
                buffers: &[vec![0; 4 * n]],
                threadgroup: &[],
            };
            let (bufs, _) = run(&plan, &m, &d, &[]);
            assert_eq!(le_words(&bufs[0]), expected, "{stem}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// The imageblock parameter's own value (its `_imageblock_base` struct) has no lowered form: the
/// `extractvalue` reading it is refused there, naming `ImageblockCause::ParameterValue`.
#[test]
fn the_imageblock_parameter_value_is_refused_where_it_is_read() {
    let bc = assemble_text("value", &parameter_value_kernel());
    for (stem, p) in committed_profiles().expect("profiles") {
        match typed_module(&bc, "odd_stride", &p) {
            Err(Error::Unsupported(u)) => {
                assert_eq!(
                    (u.feature, u.needs, u.cause),
                    (
                        Feature::Imageblocks,
                        Needs::NotImplemented,
                        Some(Cause::Imageblocks(ImageblockCause::ParameterValue))
                    ),
                    "{stem}"
                );
                let at = u.location.as_ref().and_then(|l| l.in_function());
                assert_eq!(
                    at.map(|(_, b, i)| (b, i)),
                    Some((Some(0), Some(0))),
                    "{stem}"
                );
            }
            other => panic!("{stem}: {:?}", other.map(|_| ())),
        }
    }
}

/// The cause an imageblock refusal names, as its `Display` prints it after the feature
/// (`Imageblocks: <cause>; needs ...`); `None` for any other result, or for an imageblock refusal
/// that names none.
fn imageblock_cause(r: &Result<(Plan, TypedModule), Error>) -> Option<String> {
    let Err(Error::Unsupported(u)) = r else {
        return None;
    };
    if u.feature != Feature::Imageblocks || u.needs != Needs::NotImplemented {
        return None;
    }
    let text = u.to_string();
    let (_, rest) = text.split_once(": ")?;
    let (cause, _) = rest.split_once(';')?;
    Some(cause.to_owned())
}

/// `odd_stride_kernel(8)` with a second explicit imageblock parameter after its others.
fn two_imageblocks_kernel() -> String {
    odd_stride_kernel(8)
        .replace(
            "<2 x i16> %lid, <2 x i16> %tg) {",
            "<2 x i16> %lid, <2 x i16> %tg, %\"struct.metal::_imageblock_base\" %second) {",
        )
        .replace("!2 = !{!3, !5, !6, !7}", "!2 = !{!3, !5, !6, !7, !8}")
        + "!8 = !{i32 4, !\"air.imageblock\", !\"explicit\", !\"air.imageblock_data_size\", i32 8, \
           !\"air.struct_type_info\", !4, !\"air.arg_type_align_size\", i32 4, \
           !\"air.arg_type_name\", !\"imageblock<Tagged, layout_explicit>\", !\"air.arg_name\", \
           !\"second\"}\n"
}

/// Each imageblock refusal names the structure it met (`ImageblockCause`), on every committed
/// profile: a kernel's explicit imageblock with a data size of 0 (`DataSize`), beside a second
/// one (`TwoImageblocks`), and an `air.imageblock_data` whose
/// index operand is 1 (`DataOperands`); a multisample imageblock's operation,
/// `air.get_imageblock_samples` (`MultisampleOperation`); and the owned fixture's fragment
/// imageblocks, an `[[imageblock_data]]` input and output of passes of one and four samples
/// (`FragmentData`).
#[test]
fn each_imageblock_refusal_names_its_cause() {
    let first_call = "@air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)\n  %x =";
    let kernels = [
        ("data-size", odd_stride_kernel(0), "DataSize"),
        ("two", two_imageblocks_kernel(), "TwoImageblocks"),
        (
            "operands",
            odd_stride_kernel(8).replace(
                first_call,
                "@air.imageblock_data(<2 x i16> %lid, i32 1, i16 0)\n  %x =",
            ),
            "DataOperands",
        ),
        (
            "samples",
            odd_stride_kernel(8).replace(
                "  ret void\n",
                "  %n = call i32 @air.get_imageblock_samples()\n  store i32 %n, ptr addrspace(1) \
                 %out, align 4\n  ret void\n",
            ) + "declare i32 @air.get_imageblock_samples()\n",
            "MultisampleOperation",
        ),
    ];
    let mut checked = 0;
    for (name, text, cause) in &kernels {
        assert_ne!(
            text,
            &odd_stride_kernel(8),
            "{name}: the variant's edit applies"
        );
        let bc = assemble_text(name, text);
        for (stem, p) in committed_profiles().expect("profiles") {
            let r = typed_module(&bc, "odd_stride", &p);
            assert_eq!(
                imageblock_cause(&r).as_deref(),
                Some(*cause),
                "{name} on {stem}: {:?}",
                r.as_ref().map(|_| ())
            );
            checked += 1;
        }
    }
    let fragments = assemble(engine_dir().join("ibs_sample_imageblocks.ll"));
    for entry in ["ibs_write", "ibs_add", "ibs_read", "ibs_write_masked"] {
        for (stem, p) in committed_profiles().expect("profiles") {
            let r = typed_module(&fragments, entry, &p);
            assert_eq!(
                imageblock_cause(&r).as_deref(),
                Some("FragmentData"),
                "{entry} on {stem}: {:?}",
                r.as_ref().map(|_| ())
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
}

/// The cause field of a refusal: `None` for any other result.
fn cause(r: &Result<(Plan, TypedModule), Error>) -> Option<Cause> {
    match r {
        Err(Error::Unsupported(u)) => u.cause,
        _ => None,
    }
}

/// `odd_stride_kernel(8)` with `from` replaced by `to`, which must occur in it.
fn odd_stride_with(from: &str, to: &str) -> String {
    let text = odd_stride_kernel(8);
    assert!(text.contains(from), "the edit applies: {from}");
    text.replace(from, to)
}

/// The kernel's first cell pointer, which `air.imageblock_data` makes.
const FIRST_CELL: &str =
    "  %cell = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)\n";

/// Each committed profile refuses `text`'s `odd_stride` naming `want` in its cause field.
fn refused_with_cause(name: &str, text: &str, want: ImageblockCause) {
    let bc = assemble_text(name, text);
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let r = typed_module(&bc, "odd_stride", &p);
        assert_eq!(
            cause(&r),
            Some(Cause::Imageblocks(want)),
            "{name} on {stem}: {:?}",
            r.as_ref().map(|_| ())
        );
        checked += 1;
    }
    assert!(checked > 0);
}

/// A kernel's explicit imageblock whose alignment is not a power of two has no cell layout:
/// `ImageblockCause::Layout`.
#[test]
fn an_imageblock_of_no_cell_layout_is_refused_naming_its_layout() {
    let text = odd_stride_with(
        "!\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"imageblock<Tagged",
        "!\"air.arg_type_align_size\", i32 3, !\"air.arg_type_name\", !\"imageblock<Tagged",
    );
    refused_with_cause("layout", &text, ImageblockCause::Layout);
}

/// Every read of the imageblock parameter's value that the memory planner meets names
/// `ImageblockCause::ParameterValue`, by the root the pointer or the stored aggregate reaches (the
/// parameter whose ABI role is the imageblock): a pointer extracted from it, through a `freeze`,
/// or turned into an integer, and the struct stored to device memory, through the thread's
/// memory, or with its pointer replaced by `insertvalue`.
#[test]
fn every_read_of_the_imageblock_parameter_s_value_names_it() {
    let s = "%\"struct.metal::_imageblock_base\"";
    let shapes = [
        ("extract", parameter_value_kernel()),
        (
            "freeze",
            odd_stride_with(
                FIRST_CELL,
                &format!("  %fb = freeze {s} %block\n  %cell = extractvalue {s} %fb, 0\n"),
            ),
        ),
        (
            "ptrtoint",
            odd_stride_with(
                FIRST_CELL,
                &format!(
                    "{FIRST_CELL}  %bp = extractvalue {s} %block, 0\n  %bi = ptrtoint ptr \
                     addrspace(4) %bp to i64\n  store i64 %bi, ptr addrspace(1) %out, align 8\n"
                ),
            ),
        ),
        (
            "store",
            odd_stride_with(
                FIRST_CELL,
                &format!("{FIRST_CELL}  store {s} %block, ptr addrspace(1) %out, align 8\n"),
            ),
        ),
        (
            "alloca",
            odd_stride_with(
                FIRST_CELL,
                &format!(
                    "  %a = alloca {s}, align 8\n  store {s} %block, ptr %a, align 8\n  %cell = \
                     load ptr addrspace(4), ptr %a, align 8\n"
                ),
            ),
        ),
        (
            "insertvalue",
            odd_stride_with(
                FIRST_CELL,
                &format!(
                    "{FIRST_CELL}  %s2 = insertvalue {s} %block, ptr addrspace(4) %cell, 0\n  \
                     store {s} %s2, ptr addrspace(1) %out, align 8\n"
                ),
            ),
        ),
    ];
    for (name, text) in &shapes {
        refused_with_cause(name, text, ImageblockCause::ParameterValue);
    }
}

/// An imageblock-space pointer that `air.imageblock_data` does not make, in a kernel, has no
/// cell: `ImageblockCause::CellPointer`.
#[test]
fn a_cell_pointer_not_made_by_imageblock_data_is_refused_naming_it() {
    let text = odd_stride_with(
        FIRST_CELL,
        &format!(
            "{FIRST_CELL}  %bad = inttoptr i64 64 to ptr addrspace(4)\n  store i32 7, ptr addrspace(4) %bad, align 4\n"
        ),
    );
    refused_with_cause("cell", &text, ImageblockCause::CellPointer);
}

/// The front end refuses four undecoded imageblock operations by feature, the multisample ones
/// (`air::intrinsics::UNDECODED`), and the translator names each
/// `ImageblockCause::MultisampleOperation`. Any other undecoded name is an unknown intrinsic,
/// a refusal of its own that names no imageblock cause.
#[test]
fn the_front_end_s_imageblock_refusals_are_the_multisample_operations() {
    let names: Vec<&str> = (crate::air::intrinsics::UNDECODED.iter())
        .filter(|(.., feature)| *feature == Some(Feature::Imageblocks))
        .map(|(name, ..)| *name)
        .collect();
    assert_eq!(
        names,
        [
            "air.get_imageblock_samples",
            "air.get_imageblock_num_colors",
            "air.get_color_coverage_mask",
            "air.store.implicit_imageblock.mask.",
        ]
    );
    let read = |name: &str| {
        (
            format!(
                "  %n = call i32 @{name}()\n  store i32 %n, ptr addrspace(1) %out, align 4\n  ret void\n"
            ),
            format!("declare i32 @{name}()\n"),
        )
    };
    let calls = [
        read("air.get_imageblock_samples"),
        read("air.get_imageblock_num_colors"),
        read("air.get_color_coverage_mask"),
        (
            "  call void @air.store.implicit_imageblock.mask.i32(i32 0, i32 1)\n  ret void\n"
                .to_owned(),
            "declare void @air.store.implicit_imageblock.mask.i32(i32, i32)\n".to_owned(),
        ),
    ];
    let mut checked = 0;
    for (i, (call, declaration)) in calls.iter().enumerate() {
        let text = odd_stride_with("  ret void\n", call) + declaration;
        let bc = assemble_text(&format!("multisample-{i}"), &text);
        for (stem, p) in committed_profiles().expect("profiles") {
            let r = typed_module(&bc, "odd_stride", &p);
            let Err(Error::Unsupported(u)) = &r else {
                panic!("{i} on {stem}: {:?}", r.as_ref().map(|_| ()));
            };
            assert_eq!(
                (&u.feature, u.cause),
                (
                    &Feature::Imageblocks,
                    Some(Cause::Imageblocks(ImageblockCause::MultisampleOperation))
                ),
                "{i} on {stem}: {u}"
            );
            checked += 1;
        }
    }
    let (call, declaration) = read("air.get_imageblock_coverage");
    let text = odd_stride_with("  ret void\n", &call) + &declaration;
    let bc = assemble_text("multisample-unknown", &text);
    for (stem, p) in committed_profiles().expect("profiles") {
        let r = typed_module(&bc, "odd_stride", &p);
        let Err(Error::Unsupported(u)) = &r else {
            panic!("unknown on {stem}: {:?}", r.as_ref().map(|_| ()));
        };
        assert_eq!(
            (&u.feature, u.cause),
            (&Feature::UnknownIntrinsic, None),
            "unknown on {stem}: {u}"
        );
        checked += 1;
    }
    assert!(checked > 0);
}

/// `kernel_imageblock_scaled_tile`: a 16x16 tile staged by 8x8 threads, copied whole (the
/// implicit region is the imageblock's extent, not the threadgroup's) as a four-lane and a
/// one-lane plane, whose texel is the value and three zeros.
#[test]
fn an_implicit_slice_copies_the_whole_imageblock() {
    let bc = authored("kernel_imageblock_scaled_tile");
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "kernel_imageblock_scaled_tile", &stem, &p) else {
            continue;
        };
        // Its slices are written at `thread_position_in_grid`, which differs between the
        // threadgroup's invocations: the invocation at local id 0 writes them alone.
        assert!(plan.families.texture.cooperative.is_empty(), "{stem}");
        let d = Dispatch {
            local: [8, 8],
            block: [16, 16],
            buffers: &[],
            threadgroup: &[],
        };
        let imgs = [poisoned(0, [16, 16], 1), poisoned(1, [16, 16], 1)];
        let (_, imgs) = run(&plan, &m, &d, &imgs);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let (fx, fy) = (x as f32, y as f32);
                assert_eq!(
                    texel(&imgs[0], 0, x, y),
                    [fl(fx), fl(fy), fl(fx * 0.5), fl(fy * 0.25)],
                    "{stem} colour ({x}, {y})"
                );
                assert_eq!(
                    texel(&imgs[1], 0, x, y),
                    [fl(fx + 16.0 * fy), 0, 0, 0],
                    "{stem} weight ({x}, {y})"
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0);
}

/// `kernel_imageblock_float_tile_to_array`: each four-lane plane (the second at field offset 16)
/// lands at exactly its layer; the other layers keep their poison.
#[test]
fn array_slices_land_at_their_layer() {
    for (fixture, local, layers) in [("kernel_imageblock_float_tile_to_array", 16u32, [2u32, 0])] {
        let bc = authored(fixture);
        let mut ran = 0;
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some((plan, m)) = module(&bc, fixture, &stem, &p) else {
                continue;
            };
            let d = Dispatch {
                local: [local, local],
                block: [local, local],
                buffers: &[],
                threadgroup: &[],
            };
            let imgs = [
                poisoned(0, [local, local], 3),
                poisoned(1, [local, local], 3),
            ];
            let (_, imgs) = run(&plan, &m, &d, &imgs);
            for y in 0..local {
                for x in 0..local {
                    let (fx, fy) = (x as f32, y as f32);
                    let (u, v) = (fx / 1024.0, fy / 1024.0);
                    let n = (x + 16 * y) as f32 / 1024.0;
                    let colour = [fl(1.0 + u), fl(1.0 + v), fl(1.0 - u), fl(1.0 - v)];
                    let other = [fl(2.0 + n), fl(3.0 + n), fl(4.0 + n), fl(5.0 + n)];
                    for layer in 0..3 {
                        let c = texel(&imgs[0], layer, x, y);
                        let o = texel(&imgs[1], layer, x, y);
                        let want_c = if layer == layers[0] { colour } else { POISON };
                        let want_o = if layer == layers[1] { other } else { POISON };
                        assert_eq!(c, want_c, "{stem} {fixture} colour {layer} ({x}, {y})");
                        assert_eq!(o, want_o, "{stem} {fixture} other {layer} ({x}, {y})");
                    }
                }
            }
            ran += 1;
        }
        assert!(ran > 0, "{fixture}");
    }
}

/// The storage-image choices the consumer makes for an entry's bound pixel formats on `p`.
fn choices(p: &DeviceProfile, slots: &[(u32, PixelFormat)]) -> Option<LowerInputs> {
    let mut inputs = LowerInputs::new();
    for &(index, pf) in slots {
        let choice = storage_image_choice(pf, p).ok()?;
        inputs.storage_images.insert(texture_ref(index), choice);
    }
    Some(inputs)
}

/// A kernel whose 4x4 threads each store their cell `(x, y, 7, 9)`, then, after the imageblock
/// barrier and `between`, under the guard `guard` (which defines `%g`), write the whole imageblock
/// to texture 0 at their threadgroup's position times 4: the shape `texture::cooperative` shares
/// out when the guard selects local id 0 right after the barrier.
pub(super) fn shared_slice_kernel(between: &str, guard: &str) -> String {
    format!(
        r#"%"struct.metal::_imageblock_base" = type {{ ptr addrspace(4) }}

define void @shared_slice(%"struct.metal::_imageblock_base" %block, ptr addrspace(1) %out, <2 x i16> %lid, <2 x i16> %tgp, ptr addrspace(1) %log) {{
entry:
  %cell = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)
  %x = extractelement <2 x i16> %lid, i64 0
  %y = extractelement <2 x i16> %lid, i64 1
  %xf = uitofp i16 %x to float
  %yf = uitofp i16 %y to float
  %c0 = insertelement <4 x float> <float 0.0, float 0.0, float 7.0, float 9.0>, float %xf, i64 0
  %c1 = insertelement <4 x float> %c0, float %yf, i64 1
  store <4 x float> %c1, ptr addrspace(4) %cell, align 16
  call void @air.wg.barrier(i32 8, i32 1)
{between}{guard}  br i1 %g, label %write, label %done

write:
  %first = call ptr addrspace(4) @air.imageblock_data(<2 x i16> zeroinitializer, i32 0, i16 0)
  %at = shl <2 x i16> %tgp, <i16 2, i16 2>
  call void @air.write_imageblock_slice_to_texture_2d.i16.v4f32(ptr addrspace(1) %out, ptr addrspace(4) %first, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> %at, i16 0, i1 false, i32 2)
  br label %done

done:
  ret void
}}

declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare void @air.wg.barrier(i32, i32)
declare i1 @air.all.v2i1(<2 x i1>)
declare void @air.write_imageblock_slice_to_texture_2d.i16.v4f32(ptr addrspace(1), ptr addrspace(4), i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @shared_slice, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !5, !6, !7, !8}}
!3 = !{{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 16, !"air.struct_type_info", !4, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"imageblock<Cell, layout_explicit>", !"air.arg_name", !"block"}}
!4 = !{{i32 0, i32 16, i32 0, !"float4", !"colour"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"out"}}
!6 = !{{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}}
!7 = !{{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"tgp"}}
!8 = !{{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"log"}}
"#
    )
}

/// The guard `(lid.x | lid.y) == 0`, which holds at local id 0 alone.
pub(super) const ORIGIN_GUARD: &str = "  %o = or i16 %x, %y\n  %g = icmp eq i16 %o, 0\n";

/// Run `shared_slice` (one threadgroup of 4x4 threads, a 4x4 imageblock) on every profile that
/// compiles it without inputs: whether its slice is shared (`TexturePlan::cooperative`), and the
/// texture every invocation of both scheduling orders leaves, each texel the cell's `(x, y, 7, 9)`.
fn run_shared_slice(name: &str, between: &str, guard: &str) -> Vec<bool> {
    let bc = assemble_text(name, &shared_slice_kernel(between, guard));
    let mut shared = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        let Some((plan, m)) = module(&bc, "shared_slice", &stem, &p) else {
            continue;
        };
        let d = Dispatch {
            local: [4, 4],
            block: [4, 4],
            buffers: &[vec![0; 16]],
            threadgroup: &[],
        };
        let (_, imgs) = run(&plan, &m, &d, &[poisoned(0, [4, 4], 1)]);
        for y in 0..4u32 {
            for x in 0..4u32 {
                assert_eq!(
                    texel(&imgs[0], 0, x, y),
                    [fl(x as f32), fl(y as f32), fl(7.0), fl(9.0)],
                    "{name} {stem} ({x}, {y})"
                );
            }
        }
        shared.push(!plan.families.texture.cooperative.is_empty());
    }
    assert!(!shared.is_empty(), "{name}: no profile compiled it");
    shared
}

/// A slice write right after the imageblock barrier, under a guard that holds at local id 0, with
/// operands every invocation holds alike (the threadgroup's position), is written by every
/// invocation, a strided share each (`texture::cooperative`): the guard's branch is taken by all,
/// and the texture holds every cell exactly as the one writing invocation leaves it. The guard is
/// `(lid.x | lid.y) == 0`, as `lid.x == 0 && lid.y == 0` compiles, and `all(lid == 0)`.
#[test]
fn a_slice_written_by_local_id_zero_after_the_barrier_is_shared() {
    let all = "  %e = icmp eq <2 x i16> %lid, zeroinitializer\n  %g = call i1 @air.all.v2i1(<2 x i1> %e)\n";
    for (name, guard) in [("shared", ORIGIN_GUARD), ("shared_by_all", all)] {
        let shared = run_shared_slice(name, "", guard);
        assert!(shared.iter().all(|s| *s), "{name}: {shared:?}");
    }
}

/// Fallbacks to the writing invocation's own loop, the same texels: a guard that selects another
/// invocation (`lid.x == 1`), a store between the barrier and the guard, and a guard on a value the
/// local id alone does not decide (a loaded word).
#[test]
fn a_slice_outside_the_shared_shape_keeps_its_writer() {
    let late_store = "  %li = zext i16 %x to i64\n  %lp = getelementptr inbounds i32, ptr addrspace(1) %log, i64 %li\n  store i32 1, ptr addrspace(1) %lp, align 4\n";
    let loaded = "  %w = load i32, ptr addrspace(1) %log, align 4\n  %g = icmp eq i32 %w, 0\n";
    for (name, between, guard) in [
        ("other_id", "", "  %g = icmp eq i16 %x, 1\n"),
        ("late_store", late_store, ORIGIN_GUARD),
        ("loaded_guard", "", loaded),
    ] {
        let shared = run_shared_slice(name, between, guard);
        assert!(shared.iter().all(|s| !*s), "{name}: {shared:?}");
    }
}

/// A kernel whose 4x4 threads each store the `half4` at their linear index in buffer 0 in their
/// cell, then, after the imageblock barrier and under the guard `guard` (which defines `%g`),
/// write the imageblock's `half4` slice to texture 0 at (0, 0).
fn half_slice_kernel(guard: &str) -> String {
    format!(
        r#"%"struct.metal::_imageblock_base" = type {{ ptr addrspace(4) }}

define void @half_slice(%"struct.metal::_imageblock_base" %block, ptr addrspace(1) %out, <2 x i16> %lid, ptr addrspace(1) %src) {{
entry:
  %cell = call ptr addrspace(4) @air.imageblock_data(<2 x i16> %lid, i32 0, i16 0)
  %x = extractelement <2 x i16> %lid, i64 0
  %y = extractelement <2 x i16> %lid, i64 1
  %row = shl i16 %y, 2
  %i = add i16 %row, %x
  %ii = zext i16 %i to i64
  %p = getelementptr inbounds <4 x half>, ptr addrspace(1) %src, i64 %ii
  %h = load <4 x half>, ptr addrspace(1) %p, align 8
  store <4 x half> %h, ptr addrspace(4) %cell, align 8
  call void @air.wg.barrier(i32 8, i32 1)
{guard}  br i1 %g, label %write, label %done

write:
  %first = call ptr addrspace(4) @air.imageblock_data(<2 x i16> zeroinitializer, i32 0, i16 0)
  call void @air.write_imageblock_slice_to_texture_2d.i16.v4f16(ptr addrspace(1) %out, ptr addrspace(4) %first, i1 false, <2 x i16> zeroinitializer, <2 x i16> undef, <2 x i16> zeroinitializer, i16 0, i1 false, i32 2)
  br label %done

done:
  ret void
}}

declare ptr addrspace(4) @air.imageblock_data(<2 x i16>, i32, i16)
declare void @air.wg.barrier(i32, i32)
declare void @air.write_imageblock_slice_to_texture_2d.i16.v4f16(ptr addrspace(1), ptr addrspace(4), i1, <2 x i16>, <2 x i16>, <2 x i16>, i16, i1, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @half_slice, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !5, !6, !7}}
!3 = !{{i32 0, !"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 8, !"air.struct_type_info", !4, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"imageblock<Cell, layout_explicit>", !"air.arg_name", !"block"}}
!4 = !{{i32 0, i32 8, i32 0, !"half4", !"colour"}}
!5 = !{{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<half, write>", !"air.arg_name", !"out"}}
!6 = !{{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"ushort2", !"air.arg_name", !"lid"}}
!7 = !{{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"src"}}
"#
    )
}

/// Half bit patterns a widening or a narrowing could change: NaNs of each sign, quiet and
/// signaling, with payloads; infinities; zeros; denormals; the largest finite values; and
/// ordinary values.
const HALF_PATTERNS: [u16; 20] = [
    0x7C01, 0xFE55, 0x7E00, 0x7FFF, 0xFC01, 0x7C00, 0xFC00, 0x0000, 0x8000, 0x0001, 0x83FF, 0x03FF,
    0x0400, 0x7BFF, 0xFBFF, 0x3C00, 0xC000, 0x5555, 0x1234, 0xBEEF,
];

/// A `half` slice written to an `RGBA16Float` texture hands the device each cell's halves widened
/// exactly, in the shared form (the guard local id 0 after the barrier) and the writing
/// invocation's (another invocation's guard): each texel's channels are the cell's halves'
/// widenings (the interpreter keeps `f32` texels), signaling NaNs and denormals included, and a
/// NaN for each NaN, whose stored bits are the device's conversion's.
#[test]
fn a_half_slice_hands_the_device_the_cells_halves() {
    use crate::float16::f16_bits_to_f32;
    let lane = |i: usize, l: usize| HALF_PATTERNS[(i * 4 + l) % HALF_PATTERNS.len()];
    let mut src = Vec::new();
    for i in 0..16 {
        for l in 0..4 {
            src.extend_from_slice(&lane(i, l).to_le_bytes());
        }
    }
    let mut ran = 0;
    for (name, guard) in [
        ("shared", ORIGIN_GUARD),
        ("writer", "  %g = icmp eq i16 %x, 1\n"),
    ] {
        let bc = assemble_text(name, &half_slice_kernel(guard));
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some(inputs) = choices(&p, &[(0, PixelFormat::RGBA16Float)]) else {
                continue;
            };
            let class = inputs.storage_images[&texture_ref(0)].class;
            assert_eq!(class, StorageImageClass::Identity, "{name} {stem}");
            let (plan, m) = match typed_module_with(&bc, "half_slice", &p, &inputs) {
                Ok(x) => x,
                Err(Error::NeedsInput(_) | Error::Unsupported(_)) => continue,
                Err(e) => panic!("{name} {stem}: {e}"),
            };
            assert_eq!(
                plan.families.texture.cooperative.is_empty(),
                name == "writer",
                "{name} {stem}"
            );
            let d = Dispatch {
                local: [4, 4],
                block: [4, 4],
                buffers: &[src.clone()],
                threadgroup: &[],
            };
            let (_, imgs) = run(&plan, &m, &d, &[poisoned(0, [4, 4], 1)]);
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let i = (y * 4 + x) as usize;
                    let got = texel(&imgs[0], 0, x, y);
                    for (l, &t) in got.iter().enumerate() {
                        let h = lane(i, l);
                        let what = format!("{name} {stem} ({x}, {y}) lane {l} {h:#06x}: {t:#x}");
                        if h & 0x7C00 == 0x7C00 && h & 0x3FF != 0 {
                            assert!(f32::from_bits(t).is_nan(), "{what}");
                        } else {
                            assert_eq!(t, f16_bits_to_f32(h).to_bits(), "{what}");
                        }
                    }
                }
            }
            ran += 1;
        }
    }
    assert!(ran > 0, "no profile writes a half slice");
}

/// `kernel_imageblock_wide_access` (owned, `engine/`): a `{half v}` cell (data size 2, align 2)
/// stored through its pointer as a `half2` and sliced as one from its start (`ib_half_cell`), and
/// the `{half2 v}` twin (`ib_half2_cell`). A cell holds the widest access through its pointer
/// (`RuntimeFact::ImageblockSize { cell_bytes: 4 }` for both), so each thread's `half2` is its
/// cell's own and thread (0, 0)'s slice writes every pixel of the 8x8 block its own `(x, y)`, as
/// Metal on the M3 writes for both kernels (its imageblock is 8 bytes a pixel for either).
#[test]
fn a_cell_holds_the_widest_access_through_its_pointer() {
    let bc = assemble(engine_dir().join("kernel_imageblock_wide_access.ll"));
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in ["ib_half_cell", "ib_half2_cell"] {
            let Some((plan, m)) = module(&bc, entry, &stem, &p) else {
                continue;
            };
            assert!(
                plan.facts
                    .contains(&RuntimeFact::ImageblockSize { cell_bytes: 4 }),
                "{stem}: {entry}: {:?}",
                plan.facts
            );
            let d = Dispatch {
                local: [8, 8],
                block: [8, 8],
                buffers: &[],
                threadgroup: &[],
            };
            let (_, imgs) = run(&plan, &m, &d, &[poisoned(0, [8, 8], 1)]);
            for y in 0..8 {
                for x in 0..8 {
                    let want = [fl(x as f32), fl(y as f32), 0, 0];
                    assert_eq!(texel(&imgs[0], 0, x, y), want, "{stem}: {entry} ({x}, {y})");
                }
            }
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// An integer slice stores each lane saturated to its channel's range, as every integer write to a
/// texture does (MSL 4.1 section 8.7.6): each cell's `(300 + x, -300 - y, 7, -9)` lands in
/// `RGBA8Sint` as `(127, -128, 7, -9)`, in `RGBA8Uint`, whose lanes are unsigned words, as
/// `(255, 255, 7, 255)`, and in `RGBA32Sint` as it is. Beside the slice each thread writes its cell
/// as a texel of its own, which types the slot's integers and is stored alike. In the form the
/// threads share and in the one thread's, on every profile that writes the format.
#[test]
fn an_integer_slice_saturates_to_its_channels() {
    let kernel = |guard: &str, (sign, msl): (&str, &str)| {
        let write = format!(
            "  %xw = add i32 %xi, 4\n  %a0 = insertelement <2 x i32> undef, i32 %xw, i64 0\n  %a1 = insertelement <2 x i32> %a0, i32 %yi, i64 1\n  call void @air.write_texture_2d.{sign}.v4i32(ptr addrspace(1) %out, <2 x i32> %a1, <4 x i32> %c1, i32 0, i32 2)\n"
        );
        shared_slice_kernel("", &format!("{guard}{write}"))
            .replace(
                "  %xf = uitofp i16 %x to float\n  %yf = uitofp i16 %y to float\n",
                "  %xi = zext i16 %x to i32\n  %yi = zext i16 %y to i32\n  %xf = add i32 300, %xi\n  %yf = sub i32 -300, %yi\n",
            )
            .replace("<float 0.0, float 0.0, float 7.0, float 9.0>", "<i32 0, i32 0, i32 7, i32 -9>")
            .replace("float %xf", "i32 %xf")
            .replace("float %yf", "i32 %yf")
            .replace("<4 x float>", "<4 x i32>")
            .replace("v4f32", "v4i32")
            .replace("!\"float4\", !\"colour\"", &format!("!\"{msl}4\", !\"colour\""))
            .replace("texture2d<float, write>", &format!("texture2d<{msl}, write>"))
            .replace(
                "\n!air.kernel",
                &format!("declare void @air.write_texture_2d.{sign}.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, i32, i32)\n\n!air.kernel"),
            )
    };
    let mut ran = 0;
    let mut refused = Vec::new();
    for (name, guard) in [
        ("shared", ORIGIN_GUARD),
        ("writer", "  %g = icmp eq i16 %x, 1\n"),
    ] {
        for (format, ty) in [
            (PixelFormat::RGBA8Sint, ("s", "int")),
            (PixelFormat::RGBA8Uint, ("u", "uint")),
            (PixelFormat::RGBA32Sint, ("s", "int")),
        ] {
            let bc = assemble_text(name, &kernel(guard, ty));
            for (stem, p) in committed_profiles().expect("profiles") {
                let what = format!("{name} {stem} {format:?}");
                let (plan, m) = match typed_module(&bc, "shared_slice", &p) {
                    Ok(x) => x,
                    Err(Error::Unsupported(u)) => {
                        refused.push(format!("{what}: {u}"));
                        continue;
                    }
                    Err(e) => panic!("{what}: {e}"),
                };
                let d = Dispatch {
                    local: [4, 4],
                    block: [4, 4],
                    buffers: &[vec![0; 16]],
                    threadgroup: &[],
                };
                let (_, imgs) = run_over(&plan, &m, &d, (&[poisoned(0, [8, 4], 1)], format));
                for (x, y) in (0..32i32).map(|i| (i % 8, i / 8)) {
                    let want: [i32; 4] = match format {
                        PixelFormat::RGBA8Sint => [127, -128, 7, -9],
                        PixelFormat::RGBA8Uint => [255, 255, 7, 255],
                        _ => [300 + x % 4, -300 - y, 7, -9],
                    };
                    assert_eq!(
                        texel(&imgs[0], 0, x as u32, y as u32),
                        want.map(|v| v as u32),
                        "{what} ({x}, {y})"
                    );
                }
                ran += 1;
            }
        }
    }
    assert!(ran > 0, "no profile writes an integer slice: {refused:#?}");
}

/// What thread `i` of a cell-pointer kernel is given: its own index in some, whose lowest bit is
/// set.
fn pick_of(i: u32) -> u32 {
    (i * 5 + 4) % 16
}

/// `entry` of the owned cell-pointer fixture `library`, with and without the compiler's
/// optimizations, on every profile that takes it, over one threadgroup of `grid` threads, each with
/// a cell: each thread's four words are `want` of its index and its pick.
fn cell_pointers(
    library: &str,
    entry: &str,
    grid: [u32; 2],
    threadgroup: &[(u32, u64)],
    want: impl Fn(u32, u32) -> [u32; 4],
) {
    let n = grid[0] * grid[1];
    let picks: Vec<u32> = (0..n).map(pick_of).collect();
    let mut ran = 0;
    for fixture in [library.to_string(), format!("{library}_o0")] {
        let bc = assemble(engine_dir().join(format!("../shader_programs/{fixture}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            let Some((plan, m)) = module(&bc, entry, &stem, &p) else {
                continue;
            };
            let d = Dispatch {
                local: grid,
                block: grid,
                buffers: &[
                    vec![0; (n * 16) as usize],
                    picks.iter().flat_map(|p| p.to_le_bytes()).collect(),
                ],
                threadgroup,
            };
            let (bufs, _) = run(&plan, &m, &d, &[]);
            let out = le_words(&bufs[0]);
            for i in 0..n {
                let at = 4 * i as usize;
                let want = want(i, picks[i as usize]);
                assert_eq!(out[at..at + 4], want, "{entry} {fixture} {stem} thread {i}");
            }
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// A cell's pointer lies above null's 0 as every pointer into threadgroup memory does where one of
/// them may be null, so an access through it reaches its cell, and no other word of the
/// threadgroup's memory, beside a threadgroup pointer that may be null: with memory the encoder
/// sizes, and with the kernel's own.
#[test]
fn a_cell_is_reached_beside_a_threadgroup_pointer_that_may_be_null() {
    let odd = |i: u32| pick_of(i) & 1 == 1;
    for (entry, grid, threadgroup) in [
        ("ib_beside_null", [8, 2], &[(0, 64)][..]),
        ("ib_beside_null_own", [16, 8], &[]),
    ] {
        cell_pointers(
            "imageblock_beside_null",
            entry,
            grid,
            threadgroup,
            |i, pick| {
                let next = i ^ 1;
                let (x, y) = (next % grid[0], next / grid[0]);
                let shared = if odd(next) { 2000 + next } else { 5 };
                let own = match odd(i) {
                    true if i == pick => 20000,
                    true => 0,
                    false => 10000,
                };
                [7 * next + 3, 1000 + next, y | (x << 16), shared + own]
            },
        );
    }
}

/// Two pointers into the imageblock are equal where they are one place of one cell, and places of
/// one cell are in the order of their offsets.
#[test]
fn cell_pointers_are_compared() {
    cell_pointers(
        "imageblock_pointers",
        "ip_compared",
        [8, 2],
        &[],
        |i, pick| {
            let (x, y) = (i % 8, i / 8);
            let (to, head) = (pick & 7, pick & 8 != 0);
            let other = y * 8 + to;
            let own = to == x;
            [
                if own { 1 } else { 2 },
                u32::from(own && head) + 2 * u32::from(own && !head),
                if head { 1 } else { 2 },
                if head { other } else { 100 + other },
            ]
        },
    );
}

/// A cell or null, which the run chooses: null is no cell, and a cell chosen is written.
#[test]
fn a_cell_pointer_may_be_null() {
    let head = |i: u32| match pick_of(i) & 1 {
        1 => 500 + i,
        _ => 7 * i + 3,
    };
    cell_pointers(
        "imageblock_pointers",
        "ip_chosen",
        [8, 2],
        &[],
        |i, pick| {
            let (mine, again) = (pick & 1, pick >> 1 & 1);
            [
                (1 - mine) + 2 * again,
                u32::from(mine == again) + 2 * mine,
                if again == 1 { head(i) } else { 77 },
                head(i ^ 1),
            ]
        },
    );
}
