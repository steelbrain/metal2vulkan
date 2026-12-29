//! The access family end to end: each slot bound where the device binds a kernel's buffers and
//! at its device address elsewhere, word-composed leaves, sub-word stores, and the in-shader
//! containment check against the slot's pushed bounds.
//!
//! - The end-of-buffer fixtures (`engine/buffer_end_*`) compile on every tested profile, pass
//!   L3, and compute byte-exact results on the CPU interpreter, including the untouched bytes of a
//!   sub-word store and the padding, with a zero and a non-zero bind offset.
//! - Generated kernels load and store every leaf path (aligned words, one word, byte by byte) at
//!   offsets around the end of the buffer and at `0xFFFF_FFF0..=0xFFFF_FFFF`: no access traps, an
//!   in-bounds access is exact (a `half` NaN loaded a NaN where the module reads a `half` by the
//!   device's widening, `PrecisionNote::NativeNanEncoding`), and an out-of-bounds load is 0 (the
//!   zero range) and an out-of-bounds store changes nothing.
//! - Slot forms: a `constant` allocation shorter than the window is contained in shader; the
//!   views of a bound slot are decorated `Aliased` where it has two or its argument is not declared
//!   unaliased, and a pointer selected between two slots is dispatched by root. A device-address window longer than 2³² is refused.

use std::collections::BTreeMap;

use crate::budget::SPIRV_WORDS;
use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::error::{Error, Feature, LowerFamily, Needs};
use crate::library::FunctionConstantValues;
use crate::lower::select::{LowerInputs, Plan};
use crate::pipeline::compile::{compile_bitcode, plan_bitcode, EntryRef};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Symbol};
use crate::pipeline::testing::{
    buffer_slot, check_l3, compile, device_nan_bits, engine_fixture, link_and_validate,
    llvm_assemble_text, meter, profile_without, spirv_insts, typed_module, HEADER,
};
use crate::spirv::interp::{run, Buffer, Config, InterpError, Resources};
use crate::spirv::ir::{GlobalKind, TypedModule};

/// Profiles with and without 8/16-bit storage.
const PROFILES: [&str; 3] = ["moltenvk-m3", "runtime-floor", "lavapipe"];

/// Committed profile `stem`.
fn profile_with(stem: &str) -> DeviceProfile {
    profile_without(stem, &[]).expect("profile")
}

/// The push bytes with each slot's `SlotBindOffset` residual set.
fn push_bytes(plan: &Plan, residuals: &[(u32, u32)]) -> Vec<u8> {
    let mut out = vec![0u8; 128];
    for f in &plan.push.fields {
        let (PushField::SlotBindOffset(s), PushLoc::Push { offset }) = (f.field, f.loc) else {
            continue;
        };
        let r = residuals
            .iter()
            .find(|(i, _)| *i == s.index)
            .map_or(0, |(_, r)| *r);
        let at = offset as usize;
        out[at..at + 4].copy_from_slice(&r.to_le_bytes());
    }
    out
}

/// A buffer bound at residual `r` over `data` padded to a multiple of 16 with `pad` bytes.
fn bound(index: u32, r: u32, data: &[u8], pad: u8) -> Buffer {
    let mut bytes = vec![0xEEu8; r as usize];
    bytes.extend_from_slice(data);
    while !bytes.len().is_multiple_of(16) {
        bytes.push(pad);
    }
    Buffer {
        slot: Some(buffer_slot(index)),
        address: None,
        bytes,
    }
}

/// Every tested profile.
pub(super) fn profiles() -> Vec<(String, DeviceProfile)> {
    PROFILES
        .into_iter()
        .map(|stem| (stem.to_owned(), profile_with(stem)))
        .collect()
}

/// The last byte of a 6-byte `device` buffer through the word view, with residuals 0 and 8.
#[test]
fn the_last_byte_of_a_six_byte_buffer_loads_exactly() {
    let bc = engine_fixture("buffer_end_byte_load");
    let data = [1u8, 2, 3, 4, 5, 0x9C];
    for (what, p) in profiles() {
        check_l3(&bc, "buffer_end_byte_load", &p, &what);
        let (plan, m) = typed_module(&bc, "buffer_end_byte_load", &p).expect("module");
        for r in [0u32, 8] {
            let res = Resources {
                buffers: vec![bound(0, r, &data, 0x77), bound(1, 0, &[0; 4], 0)],
                push: push_bytes(&plan, &[(0, r)]),
                spec: Default::default(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out = run(&m, &Config::default(), res).expect("run");
            assert_eq!(out.buffers[1][..4], [0x9C, 0, 0, 0], "{what} r={r}");
        }
    }
}

/// The last half (bytes 8..9) of a 10-byte buffer.
#[test]
fn the_last_half_of_a_ten_byte_buffer_loads_exactly() {
    let bc = engine_fixture("buffer_end_half_load");
    let data = [0u8, 1, 2, 3, 4, 5, 6, 7, 0x34, 0x92];
    for (what, p) in profiles() {
        check_l3(&bc, "buffer_end_half_load", &p, &what);
        let (plan, m) = typed_module(&bc, "buffer_end_half_load", &p).expect("module");
        for r in [0u32, 4] {
            let res = Resources {
                buffers: vec![bound(0, r, &data, 0x55), bound(1, 0, &[0; 4], 0)],
                push: push_bytes(&plan, &[(0, r)]),
                spec: Default::default(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out = run(&m, &Config::default(), res).expect("run");
            assert_eq!(out.buffers[1][..4], [0x34, 0x92, 0, 0], "{what} r={r}");
        }
    }
}

/// A byte store at the end of a 6-byte buffer changes only that byte; its neighbours and the
/// padding are preserved.
#[test]
fn a_byte_store_at_the_end_preserves_its_neighbours() {
    let bc = engine_fixture("buffer_end_byte_store");
    let data = [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15];
    for (what, p) in profiles() {
        check_l3(&bc, "buffer_end_byte_store", &p, &what);
        let (plan, m) = typed_module(&bc, "buffer_end_byte_store", &p).expect("module");
        for r in [0u32, 4, 12] {
            let before = bound(0, r, &data, 0x66);
            let mut want = before.bytes.clone();
            want[r as usize + 5] = 0xA5;
            let res = Resources {
                buffers: vec![before],
                push: push_bytes(&plan, &[(0, r)]),
                spec: Default::default(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out = run(&m, &Config::default(), res).expect("run");
            assert_eq!(out.buffers[0], want, "{what} r={r}");
        }
    }
}

/// A `constant` slot bound hundreds or thousands of bytes into its buffer reads its window's last
/// byte exactly at bind offsets 256 and 4096 as at 0.
#[test]
fn a_constant_slot_reads_exactly_far_above_its_descriptor_base() {
    let bc = engine_fixture("buffer_end_byte_load_constant");
    let data = [1u8, 2, 3, 4, 5, 0x9C];
    for (what, p) in profiles() {
        check_l3(&bc, "buffer_end_byte_load_constant", &p, &what);
        let (plan, m) = typed_module(&bc, "buffer_end_byte_load_constant", &p).expect("module");
        for r in [0u32, 256, 4096] {
            let res = Resources {
                buffers: vec![bound(0, r, &data, 0x44), bound(1, 0, &[0; 4], 0)],
                push: push_bytes(&plan, &[(0, r)]),
                spec: Default::default(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out =
                run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what} r={r}: {e:?}"));
            assert_eq!(out.buffers[1][..4], [0x9C, 0, 0, 0], "{what} r={r}");
        }
    }
}

/// The metadata of a kernel `name` with buffers `data` (0, read-write), `out` (1), and `params`
/// (2, read) — all `device`, element size 1.
fn meta(name: &str) -> String {
    format!(
        "!air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @{name}, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13, !14}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"data\"}}\n\
         !13 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\", !\"air.arg_name\", !\"out\"}}\n\
         !14 = !{{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"params\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// One generated leaf kernel: load `ty` from `data + params[0]` (align `align`) into `out`, or
/// store `value` there.
struct LeafKernel {
    name: &'static str,
    ty: &'static str,
    bytes: u32,
    align: u32,
    /// The stored constant and its little-endian bytes, for a store kernel.
    store: Option<(&'static str, Vec<u8>)>,
}

impl LeafKernel {
    /// What its places are multiples of: the alignment it states, but the size of a leaf of one or
    /// two bytes, which may be a lane of the vector whose alignment that is.
    fn place(&self) -> u32 {
        match self.bytes {
            1 | 2 => self.align.min(self.bytes),
            _ => self.align,
        }
    }
}

fn leaf_kernel(k: &LeafKernel) -> String {
    let name = k.name;
    let ty = k.ty;
    let a = k.align;
    let body = match &k.store {
        None => format!(
            "  %v = load {ty}, ptr addrspace(1) %p, align {a}\n  store {ty} %v, ptr addrspace(1) %1, align 16\n"
        ),
        Some((c, _)) => format!("  store {ty} {c}, ptr addrspace(1) %p, align {a}\n"),
    };
    format!(
        "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n  %p = getelementptr i8, ptr addrspace(1) %0, i32 %o\n{body}  ret void\n}}\n\n{}",
        meta(name)
    )
}

/// [`leaf_kernel`] with its offset proven a multiple of `unit` (8 or 16): `params[0]` counts
/// `unit`-byte units (a GEP over `<unit/4 x i32>`), and `data` and `out` are `uint2` or `uint4`
/// buffers (`air.arg_type_align_size` `unit`, so Metal binds them at multiples of `unit`).
fn leaf_kernel_in(k: &LeafKernel, unit: u32) -> String {
    let lanes = unit / 4;
    let name = k.name;
    let ty = k.ty;
    let a = k.align;
    let body = match &k.store {
        None => format!(
            "  %v = load {ty}, ptr addrspace(1) %p, align {a}\n  store {ty} %v, ptr addrspace(1) %1, align 16\n"
        ),
        Some((c, _)) => format!("  store {ty} {c}, ptr addrspace(1) %p, align {a}\n"),
    };
    let meta = meta(name).replace(
        "!\"air.arg_type_size\", i32 1, !\"air.arg_type_align_size\", i32 1, !\"air.arg_type_name\", !\"uchar\"",
        &format!("!\"air.arg_type_size\", i32 {unit}, !\"air.arg_type_align_size\", i32 {unit}, !\"air.arg_type_name\", !\"uint{lanes}\""),
    );
    format!(
        "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n  %p = getelementptr <{lanes} x i32>, ptr addrspace(1) %0, i32 %o\n{body}  ret void\n}}\n\n{meta}"
    )
}

fn leaf_kernels() -> Vec<LeafKernel> {
    let k = |name, ty, bytes, align| LeafKernel {
        name,
        ty,
        bytes,
        align,
        store: None,
    };
    let s = |name, ty, bytes, align, c, b: &[u8]| LeafKernel {
        name,
        ty,
        bytes,
        align,
        store: Some((c, b.to_vec())),
    };
    vec![
        k("load_i8", "i8", 1, 1),
        k("load_i16_aligned", "i16", 2, 2),
        k("load_i16_bytes", "i16", 2, 1),
        k("load_i32_aligned", "i32", 4, 4),
        k("load_i32_bytes", "i32", 4, 1),
        k("load_float3", "<3 x float>", 12, 16),
        k("load_uint4", "<4 x i32>", 16, 16),
        k("load_uchar4_bytes", "<4 x i8>", 4, 1),
        k("load_short2", "<2 x i16>", 4, 4),
        // Narrow floats are held widened; their leaves round-trip the 16 format bits, a `half`
        // NaN's as the device's widening encodes it where the module reads a `half` so.
        k("load_half", "half", 2, 2),
        k("load_half_bytes", "half", 2, 1),
        k("load_half3", "<3 x half>", 6, 8),
        k("load_bfloat", "bfloat", 2, 2),
        k("load_bfloat2", "<2 x bfloat>", 4, 4),
        // Vector leaves convert their lanes as one vector; under-aligned leaves join the words they
        // touch at the offset's shift, reading the word after them only when the leaf reaches into
        // it.
        k("load_i32_half_aligned", "i32", 4, 2),
        k("load_float2_bytes", "<2 x float>", 8, 1),
        k("load_short3_half_aligned", "<3 x i16>", 6, 2),
        k("load_half4", "<4 x half>", 8, 8),
        k("load_half2_bytes", "<2 x half>", 4, 1),
        k("load_uchar4", "<4 x i8>", 4, 4),
        k("load_uchar3_bytes", "<3 x i8>", 3, 1),
        k("load_float3_word_aligned", "<3 x float>", 12, 4),
        k("load_int4_bytes", "<4 x i32>", 16, 1),
        // A vector of more than four lanes is one leaf of chunked register value.
        k("load_int6", "<6 x i32>", 24, 32),
        k("load_int6_word_aligned", "<6 x i32>", 24, 4),
        k("load_half5_bytes", "<5 x half>", 10, 1),
        k("load_uchar8", "<8 x i8>", 8, 8),
        // A 16-byte leaf aligned to 16 is one `uvec4` of the slot's `uvec4` view, including
        // the two words of each 64-bit lane. Aligned to 4 it moves word by word.
        k("load_float4", "<4 x float>", 16, 16),
        k("load_long2", "<2 x i64>", 16, 16),
        k("load_half8", "<8 x half>", 16, 16),
        k("load_short8", "<8 x i16>", 16, 16),
        k("load_uchar16", "<16 x i8>", 16, 32),
        k("load_uint4_word_aligned", "<4 x i32>", 16, 4),
        // A lane of a packed vector, which states the alignment of the whole vector.
        k("load_i8_of_a_vector", "i8", 1, 4),
        k("load_i16_of_a_vector", "i16", 2, 8),
        k("load_half_of_a_vector", "half", 2, 4),
        s("store_i8_of_a_vector", "i8", 1, 4, "-91", &[0xA5]),
        s("store_i16_of_a_vector", "i16", 2, 4, "-4403", &[0xCD, 0xEE]),
        s("store_half_of_a_vector", "half", 2, 8, "0xHBC01", &[0x01, 0xBC]),
        s("store_i8", "i8", 1, 1, "-91", &[0xA5]),
        s("store_i16_aligned", "i16", 2, 2, "-4403", &[0xCD, 0xEE]),
        s("store_i16_bytes", "i16", 2, 1, "-4403", &[0xCD, 0xEE]),
        s(
            "store_i32_bytes",
            "i32",
            4,
            1,
            "305419896",
            &0x1234_5678u32.to_le_bytes(),
        ),
        s(
            "store_i32_aligned",
            "i32",
            4,
            4,
            "305419896",
            &0x1234_5678u32.to_le_bytes(),
        ),
        s(
            "store_uint4",
            "<4 x i32>",
            16,
            16,
            "<i32 1, i32 2, i32 3, i32 4>",
            &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0],
        ),
        s("store_half", "half", 2, 2, "0xHBC01", &[0x01, 0xBC]),
        s("store_half_bytes", "half", 2, 1, "0xH7E01", &[0x01, 0x7E]),
        s("store_bfloat", "bfloat", 2, 2, "0xRC0A1", &[0xA1, 0xC0]),
        s(
            "store_uchar3",
            "<3 x i8>",
            3,
            4,
            "<i8 7, i8 8, i8 9>",
            &[7, 8, 9],
        ),
        s(
            "store_half3",
            "<3 x half>",
            6,
            8,
            "<half 0xH3C00, half 0xHBC01, half 0xH7E01>",
            &[0x00, 0x3C, 0x01, 0xBC, 0x01, 0x7E],
        ),
        s(
            "store_i32_half_aligned",
            "i32",
            4,
            2,
            "305419896",
            &0x1234_5678u32.to_le_bytes(),
        ),
        s(
            "store_float2_bytes",
            "<2 x float>",
            8,
            1,
            "<float 1.5, float -2.0>",
            &[0, 0, 0xC0, 0x3F, 0, 0, 0, 0xC0],
        ),
        s(
            "store_short3_half_aligned",
            "<3 x i16>",
            6,
            2,
            "<i16 258, i16 -2, i16 772>",
            &[0x02, 0x01, 0xFE, 0xFF, 0x04, 0x03],
        ),
        s(
            "store_half4",
            "<4 x half>",
            8,
            8,
            "<half 0xH3C00, half 0xHBC01, half 0xH7E01, half 0xH0001>",
            &[0x00, 0x3C, 0x01, 0xBC, 0x01, 0x7E, 0x01, 0x00],
        ),
        s(
            "store_half2_bytes",
            "<2 x half>",
            4,
            1,
            "<half 0xH3C00, half 0xHBC01>",
            &[0x00, 0x3C, 0x01, 0xBC],
        ),
        s(
            "store_uchar4",
            "<4 x i8>",
            4,
            4,
            "<i8 1, i8 -2, i8 3, i8 -4>",
            &[1, 0xFE, 3, 0xFC],
        ),
        s(
            "store_int4_bytes",
            "<4 x i32>",
            16,
            1,
            "<i32 1, i32 -2, i32 305419896, i32 4>",
            &[
                1, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF, 0x78, 0x56, 0x34, 0x12, 4, 0, 0, 0,
            ],
        ),
        s(
            "store_int6",
            "<6 x i32>",
            24,
            8,
            "<i32 1, i32 -2, i32 3, i32 305419896, i32 5, i32 -6>",
            &[
                1, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF, 3, 0, 0, 0, 0x78, 0x56, 0x34, 0x12, 5, 0, 0, 0,
                0xFA, 0xFF, 0xFF, 0xFF,
            ],
        ),
        s(
            "store_float4",
            "<4 x float>",
            16,
            16,
            "<float 1.5, float -2.0, float 3.25, float 0.0>",
            &[
                0, 0, 0xC0, 0x3F, 0, 0, 0, 0xC0, 0, 0, 0x50, 0x40, 0, 0, 0, 0,
            ],
        ),
        s(
            "store_long2",
            "<2 x i64>",
            16,
            16,
            "<i64 81985529216486895, i64 -2>",
            &[
                0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01, 0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF,
            ],
        ),
        s(
            "store_half8",
            "<8 x half>",
            16,
            16,
            "<half 0xH3C00, half 0xHBC01, half 0xH7E01, half 0xH0001, half 0xH8400, half 0xH7BFF, half 0xHFC00, half 0xH0000>",
            &[
                0x00, 0x3C, 0x01, 0xBC, 0x01, 0x7E, 0x01, 0x00, 0x00, 0x84, 0xFF, 0x7B, 0x00, 0xFC,
                0x00, 0x00,
            ],
        ),
        s(
            "store_uchar16",
            "<16 x i8>",
            16,
            16,
            "<i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7, i8 8, i8 9, i8 10, i8 11, i8 12, i8 13, i8 14, i8 15, i8 -16>",
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0xF0],
        ),
        s(
            "store_uint4_word_aligned",
            "<4 x i32>",
            16,
            4,
            "<i32 1, i32 2, i32 3, i32 4>",
            &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0],
        ),
        s(
            "store_half5_half_aligned",
            "<5 x half>",
            10,
            2,
            "<half 0xH3C00, half 0xHBC01, half 0xH7E01, half 0xH0001, half 0xH8400>",
            &[0x00, 0x3C, 0x01, 0xBC, 0x01, 0x7E, 0x01, 0x00, 0x00, 0x84],
        ),
    ]
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u8).wrapping_mul(29).wrapping_add(11))
        .collect()
}

/// The probe offsets for a buffer of `size` bytes (the L0 set).
fn offsets(size: u64) -> Vec<u64> {
    let mut v: Vec<u64> = vec![0, 1, 2, 3];
    for d in 0..=17u64 {
        v.push(size.saturating_sub(d));
        v.push(size + d);
    }
    v.extend(0xFFFF_FFF0u64..=0xFFFF_FFFF);
    v.sort_unstable();
    v.dedup();
    v
}

/// Every leaf path, in-shader encoding, at offsets around the end of a 32-byte buffer and near 2^32
/// (with residuals 0 and 4 wrapping them further): no trap, exact in bounds, 0 or unchanged out of
/// bounds. Probes are skipped where the offset breaks the access's stated alignment (undefined in
/// Metal), or a narrow leaf's own ([`LeafKernel::place`]). A `half` NaN loaded, or stored from a constant, need only come back a NaN where the
/// module reads a `half` from its bits by the device's widening or encodes one by its narrowing
/// (`PrecisionNote::NativeNanEncoding`, `device_nan_bits`), whose NaN encoding is the device's.
#[test]
fn every_leaf_path_is_exact_in_bounds_and_contained_out_of_bounds() {
    let size = 32u64;
    for stem in ["moltenvk-m3", "runtime-floor"] {
        let p = profile_with(stem);
        for k in leaf_kernels() {
            let what = format!("{stem} {}", k.name);
            let bc = llvm_assemble_text(&leaf_kernel(&k));
            check_l3(&bc, k.name, &p, &what);
            let native_halves = k.ty.contains("half")
                && device_nan_bits(
                    &compile(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}")),
                );
            let (plan, m) = typed_module(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            for r in [0u32, 4] {
                for off in offsets(size) {
                    let o = off as u32;
                    let desc = u64::from(r.wrapping_add(o));
                    if desc % u64::from(k.place()) != 0 {
                        continue;
                    }
                    let data = pattern(size as usize);
                    let mut params = vec![0u8; 16];
                    params[..4].copy_from_slice(&o.to_le_bytes());
                    let mut dbuf = bound(0, r, &data, 0);
                    dbuf.bytes.truncate(r as usize + size as usize);
                    let res = Resources {
                        buffers: vec![
                            dbuf.clone(),
                            bound(1, 0, &[0; 32], 0),
                            bound(2, 0, &params, 0),
                        ],
                        push: push_bytes(&plan, &[(0, r)]),
                        spec: Default::default(),
                    };
                    let res = super::identity_harness::bind_plan_at(
                        &plan,
                        res,
                        &BTreeMap::new(),
                        &[(0, r)],
                    );
                    let res = super::identity_harness::with_zero(&plan, res);
                    let dsize = dbuf.bytes.len() as u64;
                    let n = u64::from(k.bytes);
                    let inb = dsize >= n && desc <= dsize - n;
                    let out = match run(&m, &Config::default(), res) {
                        Ok(o) => o,
                        Err(InterpError::Trap(t)) => {
                            panic!("{what} r={r} off={off:#x}: trapped {t:?}")
                        }
                        Err(e) => panic!("{what}: {e}"),
                    };
                    let at = desc as usize;
                    match &k.store {
                        None => {
                            let want: Vec<u8> = if inb {
                                dbuf.bytes[at..at + k.bytes as usize].to_vec()
                            } else {
                                vec![0; k.bytes as usize]
                            };
                            let got = &out.buffers[1][..k.bytes as usize];
                            if native_halves {
                                assert!(
                                    same_halves(got, &want),
                                    "{what} r={r} off={off:#x}: {got:?} for {want:?}"
                                );
                            } else {
                                assert_eq!(got, &want[..], "{what} r={r} off={off:#x}");
                            }
                        }
                        Some((_, bytes)) => {
                            let mut want = dbuf.bytes.clone();
                            if inb {
                                want[at..at + bytes.len()].copy_from_slice(bytes);
                            }
                            if native_halves {
                                assert!(
                                    same_halves(&out.buffers[0], &want),
                                    "{what} r={r} off={off:#x}: {:?}",
                                    out.buffers[0]
                                );
                            } else {
                                assert_eq!(out.buffers[0], want, "{what} r={r} off={off:#x}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A kernel that stores a word through a pointer selected between two slots: the root dispatch
/// (switch-at-use) writes the chosen slot only. Where the device binds a kernel's buffers and moves
/// bytes through a view of their own, each slot's two views are decorated `Aliased`; a slot's only
/// view is not, and at device addresses the slots have no view.
const SELECT_TWO: &str = r#"
define void @select_two(ptr addrspace(1) noundef "air-buffer-no-alias" %0, ptr addrspace(1) noundef "air-buffer-no-alias" %1, ptr addrspace(1) noundef "air-buffer-no-alias" %2) {
entry:
  %c = load i32, ptr addrspace(1) %2, align 4
  %b = icmp eq i32 %c, 0
  %p = select i1 %b, ptr addrspace(1) %0, ptr addrspace(1) %1
  %q = getelementptr i8, ptr addrspace(1) %p, i32 4
  store i32 305419896, ptr addrspace(1) %q, align 4
  %r = getelementptr i8, ptr addrspace(1) %p, i32 9
  %v = load i8, ptr addrspace(1) %r, align 1
  %w = getelementptr i8, ptr addrspace(1) %2, i32 8
  store i8 %v, ptr addrspace(1) %w, align 1
  ret void
}
"#;

#[test]
fn a_pointer_selected_between_two_slots_dispatches_by_root() {
    let text = format!("{HEADER}{SELECT_TWO}\n{}", meta("select_two")).replace(
        "!\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4",
        "!\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4",
    );
    let bc = llvm_assemble_text(&text);
    for (what, p) in profiles() {
        let a = compile(&bc, "select_two", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(
            a.strategies
                .entries
                .keys()
                .any(|k| k.starts_with("access.store.switch")),
            "{what}: {:?}",
            a.strategies.entries.keys().collect::<Vec<_>>()
        );
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        // Three storage slots, each of two views `OpDecorate %v Aliased` (opcode 71, decoration
        // 20) where they are bound and the profile has 8-bit storage access and `shaderInt8`: the
        // word view and the `u8[]` view (each slot moves a byte). The word view alone is not.
        let leaf = &p.fields().leaf;
        let views = if p.binds_kernel_buffers() && leaf.storage_buffer_8bit && leaf.int8 {
            6
        } else {
            0
        };
        let mut aliased = 0;
        for inst in spirv_insts(&words) {
            let op = inst[0] & 0xFFFF;
            if op == 71 && inst.get(2) == Some(&20) {
                aliased += 1;
            }
        }
        assert_eq!(aliased, views, "{what}");
        let (plan, m) = typed_module(&bc, "select_two", &p).expect("module");
        for c in [0u32, 1] {
            let mut params = vec![0u8; 16];
            params[..4].copy_from_slice(&c.to_le_bytes());
            let a0 = pattern(16);
            let a1: Vec<u8> = pattern(32).into_iter().skip(16).collect();
            let res = Resources {
                buffers: vec![
                    bound(0, 0, &a0, 0),
                    bound(1, 0, &a1, 0),
                    bound(2, 0, &params, 0),
                ],
                push: push_bytes(&plan, &[]),
                spec: Default::default(),
            };
            let res = super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out = run(&m, &Config::default(), res).expect("run");
            let (hit, miss, src) = if c == 0 { (0, 1, &a0) } else { (1, 0, &a1) };
            let mut want = src.clone();
            want[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
            assert_eq!(out.buffers[hit], want, "{what} c={c}");
            let untouched = if c == 0 { &a1 } else { &a0 };
            assert_eq!(&out.buffers[miss], untouched, "{what} c={c}");
            assert_eq!(out.buffers[2][8], src[9], "{what} c={c}");
        }
    }
}

/// A device-address slot whose `Bounded` window is longer than 2³² holds constant offsets one `u32`
/// pointer offset cannot tell apart, so selection refuses it (wide static pointers are not
/// implemented) instead of aliasing them.
#[test]
fn a_device_address_window_longer_than_four_gib_is_refused() {
    let text = format!(
        "{HEADER}define void @wide_window(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\n\
entry:\n\
  %a = load i32, ptr addrspace(1) %0, align 4\n\
  store i32 %a, ptr addrspace(1) %1, align 4\n\
  %hi = getelementptr i8, ptr addrspace(1) %0, i64 5368709120\n\
  %b = load i32, ptr addrspace(1) %hi, align 4\n\
  %o1 = getelementptr i8, ptr addrspace(1) %1, i64 4\n\
  store i32 %b, ptr addrspace(1) %o1, align 4\n\
  ret void\n\
}}\n\n{}",
        meta("wide_window")
    );
    let bc = llvm_assemble_text(&text);
    let p = profile_with("moltenvk-m3");
    let inputs = LowerInputs::new();
    let r = plan_bitcode(
        &bc,
        EntryRef::Name("wide_window"),
        &FunctionConstantValues::defaults(),
        &p,
        &inputs,
        &mut meter(),
    );
    match r {
        Err(Error::Unsupported(u)) => assert_eq!(
            (u.feature, u.needs),
            (
                Feature::Lowering(LowerFamily::Access),
                Needs::NotImplemented
            )
        ),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// Constant GEP indices whose products and sum exceed 128 bits (a 2⁶⁴ − 2-byte array of pairs,
/// indexed at `i64::MIN` twice and -1) compose in wrapping arithmetic: the offset is the low word
/// of the sum, 0xFFFF_FFFF, and selection gives a result instead of overflowing.
#[test]
fn huge_constant_gep_indices_wrap_to_the_low_word() {
    let text = format!(
        "{HEADER}define void @huge_gep(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\n\
entry:\n\
  %p = getelementptr [9223372036854775807 x [2 x i8]], ptr addrspace(1) %0, i64 -9223372036854775808, i64 -9223372036854775808, i64 -1\n\
  %q = getelementptr i8, ptr addrspace(1) %p, i32 1\n\
  %a = load i8, ptr addrspace(1) %q, align 1\n\
  store i8 %a, ptr addrspace(1) %1, align 1\n\
  ret void\n\
}}\n\n{}",
        meta("huge_gep")
    );
    let bc = llvm_assemble_text(&text);
    for (what, p) in profiles() {
        let (plan, m) = match typed_module(&bc, "huge_gep", &p) {
            Ok(x) => x,
            Err(e) => panic!("{what}: {e}"),
        };
        let data = pattern(16);
        let res = Resources {
            buffers: vec![bound(0, 0, &data, 0), bound(1, 0, &[0xAB; 16], 0)],
            push: push_bytes(&plan, &[]),
            spec: Default::default(),
        };
        let res = super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[]);
        let res = super::identity_harness::with_zero(&plan, res);
        let out = run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what}: {e}"));
        // 0xFFFF_FFFF + 1 wraps to offset 0.
        assert_eq!(out.buffers[1][0], data[0], "{what}");
    }
}

/// The opcodes of a SPIR-V module's instructions, in order.
fn opcodes(words: &[u32]) -> Vec<u16> {
    let mut out = Vec::new();
    for inst in spirv_insts(words) {
        out.push((inst[0] & 0xFFFF) as u16);
    }
    out
}

/// A kernel that loads `n` words of `data` at `params[0] + 8i` and stores their sum to `out`.
fn summing_kernel(name: &str, n: u32) -> String {
    let mut body = String::from("  %s0 = add i32 0, 0\n");
    for i in 0..n {
        body.push_str(&format!(
            "  %o{i} = add i32 %o, {}\n  %p{i} = getelementptr i8, ptr addrspace(1) %0, i32 %o{i}\n  %v{i} = load i32, ptr addrspace(1) %p{i}, align 4\n  %s{} = add i32 %s{i}, %v{i}\n",
            8 * i,
            i + 1
        ));
    }
    format!(
        "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n{body}  store i32 %s{n}, ptr addrspace(1) %1, align 4\n  ret void\n}}\n\n{}",
        meta(name)
    )
}

/// A block loads a slot's bind offset once, however many of its accesses use the slot, so each
/// further aligned word load of the slot adds exactly its one `OpLoad`; the sum is exact.
#[test]
fn a_block_loads_each_push_field_once() {
    const LOAD: u16 = crate::spv::Op::Load as u16;
    for (what, p) in profiles() {
        let mut loads = Vec::new();
        for n in [1u32, 3] {
            let name = if n == 1 { "sum_one" } else { "sum_three" };
            let bc = llvm_assemble_text(&summing_kernel(name, n));
            check_l3(&bc, name, &p, &what);
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let words = &a.module.words;
            loads.push(opcodes(words).iter().filter(|o| **o == LOAD).count());
            if n == 3 {
                let (plan, m) = typed_module(&bc, name, &p).unwrap_or_else(|e| panic!("{e}"));
                let data = pattern(64);
                let mut params = vec![0u8; 16];
                params[..4].copy_from_slice(&4u32.to_le_bytes());
                let res = Resources {
                    buffers: vec![
                        bound(0, 0, &data, 0),
                        bound(1, 0, &[0; 16], 0),
                        bound(2, 0, &params, 0),
                    ],
                    push: push_bytes(&plan, &[(0, 0)]),
                    spec: Default::default(),
                };
                let res =
                    super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, 0)]);
                let res = super::identity_harness::with_zero(&plan, res);
                let out = run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{e:?}"));
                let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
                let want = word(4).wrapping_add(word(12)).wrapping_add(word(20));
                assert_eq!(out.buffers[1][..4], want.to_le_bytes(), "{what}");
            }
        }
        assert_eq!(loads[1], loads[0] + 2, "{what}: loads {loads:?}");
    }
}

/// A kernel storing 7 through `out + 8` when `params[0] == 0`; the pointer is computed in the
/// entry block (`crossing`) or in the block that stores through it.
fn guarded_store(name: &str, crossing: bool) -> String {
    let gep = "  %p = getelementptr i8, ptr addrspace(1) %1, i32 8\n";
    let (early, late) = if crossing { (gep, "") } else { ("", gep) };
    format!(
        "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n{early}  %c = icmp eq i32 %o, 0\n  br i1 %c, label %a, label %b\na:\n{late}  store i32 7, ptr addrspace(1) %p, align 4\n  br label %b\nb:\n  ret void\n}}\n\n{}",
        meta(name)
    )
}

/// A block-crossing value whose emitted value is a constant (a buffer pointer at a constant offset)
/// is used as that constant where another block imports it: the function body is the one of the
/// kernel computing the pointer where it stores through it (no copy of a loaded variable, no
/// extraction of its offset).
#[test]
fn a_constant_crossing_value_is_used_as_the_constant() {
    const FUNCTION: u16 = crate::spv::Op::Function as u16;
    for (what, p) in profiles() {
        let mut bodies = Vec::new();
        for (name, crossing) in [("store_late", false), ("store_crossing", true)] {
            let bc = llvm_assemble_text(&guarded_store(name, crossing));
            check_l3(&bc, name, &p, &what);
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let ops = opcodes(&a.module.words);
            let start = ops.iter().position(|o| *o == FUNCTION).expect("a function");
            bodies.push(ops[start..].to_vec());
        }
        assert_eq!(bodies[0], bodies[1], "{what}");
    }
}

/// A kernel loading `data[params[0]]` in the entry block and, when it is 0, storing it (`second`:
/// plus `data[params[0] + 8]`, loaded in that block) to `out`.
fn two_block_kernel(name: &str, second: bool) -> String {
    let late = if second {
        "  %q = getelementptr i8, ptr addrspace(1) %0, i32 %o8\n  %w = load i32, ptr addrspace(1) %q, align 4\n  %s = add i32 %v, %w\n"
    } else {
        "  %s = add i32 %v, 0\n"
    };
    format!(
        "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n  %o8 = add i32 %o, 8\n  %p = getelementptr i8, ptr addrspace(1) %0, i32 %o\n  %v = load i32, ptr addrspace(1) %p, align 4\n  %c = icmp eq i32 %v, 0\n  br i1 %c, label %a, label %b\na:\n{late}  store i32 %s, ptr addrspace(1) %1, align 4\n  br label %b\nb:\n  ret void\n}}\n\n{}",
        meta(name)
    )
}

/// A push field the entry block loaded is not loaded again by a later block, so a later block's
/// further word load of the slot adds exactly its one `OpLoad`.
#[test]
fn a_push_field_the_entry_block_loaded_is_not_reloaded() {
    const LOAD: u16 = crate::spv::Op::Load as u16;
    for (what, p) in profiles() {
        let mut loads = Vec::new();
        for (name, second) in [("entry_only", false), ("entry_and_later", true)] {
            let bc = llvm_assemble_text(&two_block_kernel(name, second));
            check_l3(&bc, name, &p, &what);
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            loads.push(
                opcodes(&a.module.words)
                    .iter()
                    .filter(|o| **o == LOAD)
                    .count(),
            );
        }
        assert_eq!(loads[1], loads[0] + 1, "{what}: loads {loads:?}");
    }
}

/// The word cap holds on the emitted words: a public fixture (a storage texture write) compiles at
/// a cap equal to its emitted words and is refused with `SpirvWords` one word below.
#[test]
fn the_word_cap_holds_on_the_emitted_words() {
    let bc = engine_fixture("storage_texture_write");
    let p = profile_with("moltenvk-m3");
    let entry = EntryRef::Name("storage_texture_write");
    let consts = FunctionConstantValues::defaults();
    let inputs = LowerInputs::new();
    let words = compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), SPIRV_WORDS)
        .expect("compile")
        .module
        .words
        .len() as u64;
    compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), words)
        .expect("compiles at a cap of its emitted words");
    assert_eq!(
        compile_bitcode(&bc, entry, &consts, &p, &inputs, &mut meter(), words - 1).unwrap_err(),
        Error::LimitExceeded(crate::error::Limit::SpirvWords)
    );
}

/// With typed narrow views (`u16[]` on `moltenvk-m3` without 8-bit storage access, `u8[]` on the
/// 2023 baseline, both on `moltenvk-m3`), every generated leaf kernel is exact in bounds and
/// contained out of bounds at bind residuals that are not multiples of 4: a narrow unit's index
/// follows the consumer's contract (descriptor base congruent to the Metal address modulo 4), and a
/// sub-word store through a unit leaves its neighbours unchanged. A `half` NaN loaded, or stored
/// from a constant, need only come back a NaN where the module reads a `half` from its bits by the
/// device's widening or encodes one by its narrowing (`PrecisionNote::NativeNanEncoding`,
/// `device_nan_bits`), whose NaN encoding is the device's.
#[test]
fn narrow_units_are_exact_at_every_bind_residual() {
    let size = 32u64;
    const NO8: &[VkFeature] = &[VkFeature::StorageBuffer8BitAccess];
    let profiles: [(&str, &[VkFeature]); 3] = [
        ("moltenvk-m3", &[]),
        ("moltenvk-m3", NO8),
        ("runtime-floor", &[]),
    ];
    for (stem, removed) in profiles {
        let p = profile_without(stem, removed).expect("profile");
        for k in leaf_kernels() {
            let what = format!("{stem} -{removed:?} {}", k.name);
            let bc = llvm_assemble_text(&leaf_kernel(&k));
            check_l3(&bc, k.name, &p, &what);
            let native_halves = k.ty.contains("half")
                && device_nan_bits(
                    &compile(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}")),
                );
            let (plan, m) = typed_module(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let mut probes: Vec<u32> = (0..=9).collect();
            probes.extend(size as u32 - 9..=size as u32 + 1);
            for r in [1u32, 2, 3, 6] {
                for &o in &probes {
                    let desc = u64::from(r + o);
                    if desc % u64::from(k.place()) != 0 {
                        continue;
                    }
                    let data = pattern(size as usize);
                    let mut params = vec![0u8; 16];
                    params[..4].copy_from_slice(&o.to_le_bytes());
                    let mut dbuf = bound(0, r, &data, 0);
                    dbuf.bytes.truncate(r as usize + size as usize);
                    // A whole number of words is bound.
                    while !dbuf.bytes.len().is_multiple_of(4) {
                        dbuf.bytes.push(0x5A);
                    }
                    let res = Resources {
                        buffers: vec![
                            dbuf.clone(),
                            bound(1, 0, &[0; 32], 0),
                            bound(2, 0, &params, 0),
                        ],
                        push: push_bytes(&plan, &[(0, r)]),
                        spec: Default::default(),
                    };
                    let res = super::identity_harness::bind_plan_at(
                        &plan,
                        res,
                        &BTreeMap::new(),
                        &[(0, r)],
                    );
                    let res = super::identity_harness::with_zero(&plan, res);
                    let dsize = dbuf.bytes.len() as u64;
                    let inb = desc + u64::from(k.bytes) <= dsize;
                    let out = run(&m, &Config::default(), res)
                        .unwrap_or_else(|e| panic!("{what} r={r} off={o}: {e:?}"));
                    let at = desc as usize;
                    match &k.store {
                        None => {
                            let want: Vec<u8> = if inb {
                                dbuf.bytes[at..at + k.bytes as usize].to_vec()
                            } else {
                                vec![0; k.bytes as usize]
                            };
                            let got = &out.buffers[1][..k.bytes as usize];
                            if native_halves {
                                assert!(
                                    same_halves(got, &want),
                                    "{what} r={r} off={o}: {got:?} for {want:?}"
                                );
                            } else {
                                assert_eq!(got, &want[..], "{what} r={r} off={o}");
                            }
                        }
                        Some((_, bytes)) => {
                            let mut want = dbuf.bytes.clone();
                            if inb {
                                want[at..at + bytes.len()].copy_from_slice(bytes);
                            }
                            if native_halves {
                                assert!(
                                    same_halves(&out.buffers[0], &want),
                                    "{what} r={r} off={o}: {:?}",
                                    out.buffers[0]
                                );
                            } else {
                                assert_eq!(out.buffers[0], want, "{what} r={r} off={o}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Whether the little-endian `half` patterns `got` are `want`'s, a NaN pattern any NaN.
fn same_halves(got: &[u8], want: &[u8]) -> bool {
    let nan = |h: u16| h & 0x7C00 == 0x7C00 && h & 0x3FF != 0;
    got.len() == want.len()
        && got
            .as_chunks::<2>()
            .0
            .iter()
            .zip(want.as_chunks::<2>().0)
            .all(|(g, w)| {
                let (g, w) = (u16::from_le_bytes(*g), u16::from_le_bytes(*w));
                g == w || (nan(g) && nan(w))
            })
}

/// The variables bound to kernel buffer slot `index`: its word view and its narrow views.
pub(super) fn views_of(m: &TypedModule, index: u32) -> usize {
    m.globals()
        .iter()
        .filter(|g| g.kind == GlobalKind::Resource(buffer_slot(index)))
        .count()
}

/// A narrow-view case: the profile, its removed features, the kernel, the views of `data` and of
/// `out`, and whether a sub-word store's atomics remain.
type NarrowCase = (
    &'static str,
    &'static [VkFeature],
    &'static str,
    usize,
    usize,
    bool,
);

/// A storage slot gets a narrow view of a unit exactly when one of its accesses reads or writes a
/// leaf in whole units of that width and the profile has the width's storage access and integer
/// type; a store through one is a plain store, without the sub-word store's atomics.
#[test]
fn narrow_views_are_declared_where_the_profile_accesses_the_unit() {
    const ATOMIC_AND: u16 = crate::spv::Op::AtomicAnd as u16;
    const ATOMIC_OR: u16 = crate::spv::Op::AtomicOr as u16;
    const NO16: &[VkFeature] = &[VkFeature::StorageBuffer16BitAccess];
    const NO8: &[VkFeature] = &[VkFeature::StorageBuffer8BitAccess];
    const NO_NARROW: &[VkFeature] = &[
        VkFeature::StorageBuffer16BitAccess,
        VkFeature::StorageBuffer8BitAccess,
    ];
    let cases: [NarrowCase; 14] = [
        ("moltenvk-m3", &[], "store_half", 2, 0, false),
        ("moltenvk-m3", &[], "store_i8", 2, 0, false),
        ("moltenvk-m3", &[], "store_uchar3", 3, 0, false),
        ("moltenvk-m3", &[], "store_half3", 2, 0, false),
        // The loaded half is stored to `out` as an aligned leaf with a 2-byte partial word.
        ("moltenvk-m3", &[], "load_half", 2, 2, false),
        ("moltenvk-m3", &[], "load_i32_aligned", 1, 1, false),
        // An under-aligned leaf joins words: no unit holds it.
        ("moltenvk-m3", &[], "store_i16_bytes", 1, 0, true),
        ("moltenvk-m3", NO16, "store_half", 1, 0, true),
        ("moltenvk-m3", NO8, "store_half", 2, 0, false),
        ("moltenvk-m3", NO8, "store_i8", 1, 0, true),
        // Without narrow storage access (below the runtime's floor, which requires both widths)
        // every sub-word store joins its word; with 8-bit access alone a byte store does not.
        ("runtime-floor", NO_NARROW, "store_half", 1, 0, true),
        ("runtime-floor", NO_NARROW, "store_i8", 1, 0, true),
        ("runtime-floor", NO16, "store_half", 1, 0, true),
        ("runtime-floor", NO16, "store_i8", 2, 0, false),
    ];
    let kernels = leaf_kernels();
    for (stem, removed, name, data_views, out_views, atomics) in cases {
        let what = format!("{stem} -{removed:?} {name}");
        let k = kernels.iter().find(|k| k.name == name).expect("kernel");
        let p = profile_without(stem, removed).expect("profile");
        let bc = llvm_assemble_text(&leaf_kernel(k));
        check_l3(&bc, name, &p, &what);
        let (_, m) = typed_module(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        // A slot reached at its device address has no view; its units are the address's own.
        let (data_views, out_views) = match p.binds_kernel_buffers() {
            true => (data_views, out_views),
            false => (0, 0),
        };
        assert_eq!(views_of(&m, 0), data_views, "{what}: views of data");
        assert_eq!(views_of(&m, 1), out_views, "{what}: views of out");
        let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let ops = opcodes(&a.module.words);
        assert_eq!(
            ops.iter().any(|o| *o == ATOMIC_AND || *o == ATOMIC_OR),
            atomics,
            "{what}: sub-word store atomics"
        );
    }
}

/// The buffer-slot variables of serialized module words `words` (relocations `relocs`): each
/// variable's id with its binding symbol, and the ids decorated `decoration`.
fn buffer_views(
    words: &[u32],
    relocs: &[(Symbol, u32)],
    decoration: u32,
) -> (Vec<(u32, ResourceSlot)>, Vec<u32>) {
    const DECORATE: u32 = crate::spv::Op::Decorate as u32;
    let views = relocs
        .iter()
        .filter_map(|(s, at)| match s {
            Symbol::Binding(slot) if slot.kind == ResourceKind::Buffer => words
                .get((*at as usize).checked_sub(2)?)
                .map(|id| (*id, *slot)),
            _ => None,
        })
        .collect();
    let mut decorated = Vec::new();
    for inst in spirv_insts(words) {
        if inst[0] & 0xFFFF == DECORATE && inst.get(2) == Some(&decoration) {
            decorated.push(inst[1]);
        }
    }
    (views, decorated)
}

/// `NonWritable` and `Aliased`, as `OpDecorate` spells them.
const NON_WRITABLE: u32 = 24;
const ALIASED: u32 = 20;

/// The buffer slots of compiled module `a` whose views are decorated `decoration`; every view of
/// a slot is decorated alike.
fn slots_decorated(a: &crate::library::FunctionArtifact, decoration: u32, what: &str) -> Vec<u32> {
    let (views, ids) = buffer_views(&a.module.words, &a.module.relocs, decoration);
    let mut slots: BTreeMap<u32, Vec<bool>> = BTreeMap::new();
    for (id, slot) in views {
        slots.entry(slot.index).or_default().push(ids.contains(&id));
    }
    slots
        .into_iter()
        .filter_map(|(index, decorated)| {
            assert!(
                decorated.iter().all(|d| *d == decorated[0]),
                "{what}: views of slot {index} decorated {decorated:?}"
            );
            decorated[0].then_some(index)
        })
        .collect()
}

/// A kernel's buffer argument that Metal's compiler declares unaliased (`air-buffer-no-alias`)
/// and that no store, atomic, volatile or coherent access of the kernel reaches is decorated
/// `NonWritable` (RADV then reads a uniform address of it with a scalar load); a written slot is
/// not, and without the attribute no slot is, since another argument may be bound over the same
/// memory. On every tested profile, the sum stays exact on the CPU
/// interpreter (`a_block_loads_each_push_field_once`).
#[test]
fn an_unaliased_unwritten_buffer_is_non_writable() {
    let base = summing_kernel("unwritten", 2);
    let cases: [(&str, String, &[u32]); 4] = [
        ("unaliased", base.clone(), &[0, 2]),
        (
            "aliased",
            base.replace(" \"air-buffer-no-alias\"", ""),
            &[],
        ),
        (
            "data_written",
            base.replace(
                "  store i32 %s2, ptr addrspace(1) %1, align 4\n",
                "  store i32 %s2, ptr addrspace(1) %1, align 4\n  store i32 %s2, ptr addrspace(1) %0, align 4\n",
            ),
            &[2],
        ),
        (
            "params_volatile",
            base.replace(
                "  %o = load i32, ptr addrspace(1) %2, align 4\n",
                "  %o = load volatile i32, ptr addrspace(1) %2, align 4\n",
            ),
            &[0],
        ),
    ];
    for (case, text, want) in &cases {
        assert!(
            *case == "unaliased" || *text != base,
            "{case}: the case changes the kernel"
        );
        let bc = llvm_assemble_text(text);
        for (what, p) in profiles() {
            let what = format!("{what} {case}");
            let a = compile(&bc, "unwritten", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            // A slot reached at its device address has no view to decorate.
            let want: &[u32] = if p.binds_kernel_buffers() { want } else { &[] };
            assert_eq!(slots_decorated(&a, NON_WRITABLE, &what), want, "{what}");
        }
    }
}

/// A kernel's buffer argument the AIR declares unaliased is not decorated `Aliased` where its
/// memory has one view, a buffer the kernel writes included: a store to one argument leaves what
/// another reads as it was, so the device may keep the value it loaded. The views of one buffer in
/// two element widths are one memory and stay `Aliased`, as every view of an argument without the
/// attribute does.
#[test]
fn an_unaliased_buffer_with_one_view_is_not_aliased() {
    // `out` (slot 1) is written between two loads of `data` (slot 0), and `data` is written too.
    let base = summing_kernel("apart", 2).replace(
        "  store i32 %s2, ptr addrspace(1) %1, align 4\n",
        "  store i32 %s2, ptr addrspace(1) %1, align 4\n  %again = load i32, ptr addrspace(1) %0, align 4\n  store i32 %again, ptr addrspace(1) %0, align 4\n",
    );
    let bytes = base.replace(
        "  store i32 %again, ptr addrspace(1) %0, align 4\n",
        "  %low = trunc i32 %again to i8\n  store i8 %low, ptr addrspace(1) %0, align 1\n",
    );
    assert_ne!(base, bytes, "the byte store replaces the word store");
    let declared = base.replace(" \"air-buffer-no-alias\"", "");
    for (case, text) in [
        ("words", &base),
        ("bytes", &bytes),
        ("undeclared", &declared),
    ] {
        let bc = llvm_assemble_text(text);
        let bound: Vec<_> = (super::engine_word_phases::bound_identity_profiles().into_iter())
            .filter(|(_, p)| p.binds_kernel_buffers())
            .collect();
        assert!(
            !bound.is_empty(),
            "a committed profile binds a kernel's buffers"
        );
        for (what, p) in bound {
            let what = format!("{what} {case}");
            let a = compile(&bc, "apart", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let leaf = &p.fields().leaf;
            let want: &[u32] = match case {
                "undeclared" => &[0, 1, 2],
                "bytes" if leaf.storage_buffer_8bit && leaf.int8 => &[0],
                _ => &[],
            };
            assert_eq!(slots_decorated(&a, ALIASED, &what), want, "{what}");
        }
    }
}

/// A buffer that a kernel reads with an atomic, a volatile or a coherent load and never writes stays
/// `Aliased`, though the AIR declares it unaliased: another dispatch may write it meanwhile. One
/// that an atomic of the kernel writes, and one it reads plainly, are not.
#[test]
fn a_buffer_another_dispatch_may_write_stays_aliased() {
    let base = summing_kernel("looked_at", 2);
    let plain = "  %o = load i32, ptr addrspace(1) %2, align 4\n";
    assert!(base.contains(plain), "the load of slot 2");
    let load = |call: &str, declared: &str| {
        let text = base.replace(plain, &format!("  %o = {call}\n"));
        format!("{text}\ndeclare i32 {declared}\n")
    };
    let cases: [(&str, String, &[u32]); 5] = [
        ("plain", base.clone(), &[]),
        (
            "atomic",
            load(
                "call i32 @air.atomic.global.load.i32(ptr addrspace(1) %2, i32 0, i32 2, i1 true)",
                "@air.atomic.global.load.i32(ptr addrspace(1), i32, i32, i1)",
            ),
            &[2],
        ),
        (
            "volatile",
            base.replace(plain, &plain.replace("load i32", "load volatile i32")),
            &[2],
        ),
        (
            "coherent",
            load(
                "call i32 @air.load.device_coherent.i32.p1i32(ptr addrspace(1) %2)",
                "@air.load.device_coherent.i32.p1i32(ptr addrspace(1))",
            ),
            &[2],
        ),
        (
            "written",
            load(
                "call i32 @air.atomic.global.or.u.i32(ptr addrspace(1) %2, i32 0, i32 0, i32 2, i1 true)",
                "@air.atomic.global.or.u.i32(ptr addrspace(1), i32, i32, i32, i1)",
            ),
            &[],
        ),
    ];
    let mut seen = 0;
    for (case, text, want) in &cases {
        let bc = llvm_assemble_text(text);
        for (what, p) in super::engine_word_phases::bound_identity_profiles() {
            if !p.binds_kernel_buffers() {
                continue;
            }
            let what = format!("{what} {case}");
            let a = compile(&bc, "looked_at", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert_eq!(slots_decorated(&a, ALIASED, &what), *want, "{what}");
            seen += 1;
        }
    }
    assert!(seen > 0, "a committed profile binds a kernel's buffers");
}

/// The bind offsets the 16-byte leaves are checked at, each inside the 48-byte buffer: zero, below
/// 16, a multiple of 16, and past 32.
const VEC4_RESIDUALS: [u32; 5] = [0, 4, 12, 16, 36];

/// The bind offsets the 8-byte leaves are checked at, each inside the 48-byte buffer: zero, below
/// 8, a multiple of 8 and not of 16, a multiple of 16, and past 32.
const VEC2_RESIDUALS: [u32; 6] = [0, 4, 8, 16, 24, 36];

/// A 16-byte leaf whose alignment is at least 16 at an offset proven a multiple of 16
/// ([`leaf_kernel_in`] over `uint4` buffers) is one element of the slot's `uvec4` view (declared beside the word
/// view, and stored with one `OpStore`), on every tested profile; aligned to 4,
/// or at an offset nothing proves a multiple of 16 ([`leaf_kernel`]'s byte offset from a buffer,
/// whatever its `align`), it moves word by word (four stores, no `uvec4` view of the slot it stores
/// to). At every residual its buffer's alignment allows, a descriptor offset that is a multiple of
/// 16 reads and writes exactly the leaf's 16 bytes of a 48-byte range (a `half` NaN stored from a
/// constant a NaN where the module encodes it by the device's narrowing, `device_nan_bits`), and
/// with the in-shader check the offset past the range reads 0 and writes nothing.
#[test]
fn sixteen_byte_leaves_move_as_one_uvec4() {
    let kernels = leaf_kernels();
    let sixteen: Vec<LeafKernel> = kernels
        .into_iter()
        .filter(|k| k.bytes == 16 && k.align >= 4)
        .collect();
    assert_eq!(sixteen.len(), 13, "the aligned 16-byte leaf kernels");
    leaves_move_as_one_vector(&sixteen, 16, &VEC4_RESIDUALS);
}

/// An 8-byte leaf whose alignment is at least 8 at an offset proven a multiple of 8
/// ([`leaf_kernel_in`] over `uint2` buffers) is one element of the slot's `uvec2` view (declared
/// beside the word view, and stored with one `OpStore`). This holds for two 32-bit lanes,
/// one 64-bit lane, `half4` and a chunked `uchar8`. Aligned to 4, or at an offset
/// nothing proves a multiple of 8, it moves word by word (two stores, no `uvec2` view of the slot
/// it stores to). At every residual its buffer's alignment allows, the leaf's 8 bytes of a 48-byte
/// range are read and written exactly, on every tested profile, and with the
/// in-shader check the offset past the range reads 0 and writes nothing.
#[test]
fn eight_byte_leaves_move_as_one_uvec2() {
    let mut eight: Vec<LeafKernel> = leaf_kernels()
        .into_iter()
        .filter(|k| k.bytes == 8 && k.align >= 4)
        .collect();
    let k = |name, ty, align| LeafKernel {
        name,
        ty,
        bytes: 8,
        align,
        store: None,
    };
    let s = |name, ty, align, c, b: &[u8]| LeafKernel {
        name,
        ty,
        bytes: 8,
        align,
        store: Some((c, b.to_vec())),
    };
    let float2 = [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat();
    eight.extend([
        k("load_float2", "<2 x float>", 8),
        k("load_long", "i64", 8),
        k("load_float2_word_aligned", "<2 x float>", 4),
        s(
            "store_float2",
            "<2 x float>",
            8,
            "<float 1.5, float -2.0>",
            &float2,
        ),
        s(
            "store_long",
            "i64",
            8,
            "-81985529216486896",
            &(-81_985_529_216_486_896i64).to_le_bytes(),
        ),
        s(
            "store_float2_word_aligned",
            "<2 x float>",
            4,
            "<float 1.5, float -2.0>",
            &float2,
        ),
    ]);
    assert_eq!(eight.len(), 9, "the aligned 8-byte leaf kernels");
    leaves_move_as_one_vector(&eight, 8, &VEC2_RESIDUALS);
}

/// The `OpBitcast`s of serialized module `words` whose operand holds 64-bit integer lanes and
/// whose result holds 32-bit lanes, integer or float: the bitcast `FunctionBuilder::integer_words`
/// keeps out of every module, each word taken by a conversion and a shift instead.
pub(super) fn wide_lane_bitcasts(words: &[u32]) -> usize {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::Op;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    // Each numeric type's lane, `(integer, width)`, and each value's type.
    let mut lanes: BTreeMap<u32, (bool, u32)> = BTreeMap::new();
    let mut types: BTreeMap<u32, u32> = BTreeMap::new();
    for i in &module.instructions {
        match (i.opcode, i.result_id, i.operands.first()) {
            (Op::TypeInt, Some(id), Some(Operand::Word(width))) => {
                lanes.insert(id, (true, *width));
            }
            (Op::TypeFloat, Some(id), Some(Operand::Word(width))) => {
                lanes.insert(id, (false, *width));
            }
            (Op::TypeVector, Some(id), Some(Operand::IdRef(lane))) => {
                if let Some(lane) = lanes.get(lane).copied() {
                    lanes.insert(id, lane);
                }
            }
            _ => {}
        }
        if let (Some(ty), Some(id)) = (i.result_type, i.result_id) {
            types.insert(id, ty);
        }
    }
    (module.instructions.iter())
        .filter(|i| i.opcode == Op::Bitcast)
        .filter(|i| {
            let Some(Operand::IdRef(a)) = i.operands.first() else {
                return false;
            };
            let from = types.get(a).and_then(|ty| lanes.get(ty));
            let to = i.result_type.and_then(|ty| lanes.get(&ty));
            matches!((from, to), (Some((true, 64)), Some((_, 32))))
        })
        .count()
}

/// The constants of serialized module `words` that a 64-bit `OpIAdd` or `OpISub` takes and that
/// lie in `2^31..2^32`. AMD's Windows compiler writes such an add or subtraction with the constant
/// as a 32-bit literal, which the hardware sign-extends, so an address it adds to is 4 GiB off.
pub(super) fn constants_a_wide_add_misreads(words: &[u32]) -> Vec<u64> {
    use super::engine_identity_contain::insts;
    use crate::spv::Op;
    const TYPE_INT: u32 = Op::TypeInt as u32;
    const CONSTANT: u32 = Op::Constant as u32;
    const IADD: u32 = Op::IAdd as u32;
    const ISUB: u32 = Op::ISub as u32;
    let (mut wide, mut held, mut found) = (Vec::new(), BTreeMap::new(), Vec::new());
    for (op, i) in insts(words) {
        match (op, i) {
            (TYPE_INT, [_, id, 64, _]) => wide.push(*id),
            (CONSTANT, [_, ty, id, low, 0]) if wide.contains(ty) && low >> 31 == 1 => {
                held.insert(*id, u64::from(*low));
            }
            (IADD | ISUB, [_, _, _, a, b]) => {
                found.extend([a, b].into_iter().filter_map(|x| held.get(x)));
            }
            _ => {}
        }
    }
    found
}

/// No 64-bit integer lane crosses an `OpBitcast` into 32-bit lanes, integer or float, in the
/// module of a kernel that moves one: a `long` and a `long2` leaf through a slot's words and
/// through its `uvec2` or `uvec4` view, and MSL's `as_type` of a `ulong` to `uint2` and to
/// `float2` and of a `long2` to `int4` and to `float4`, on every tested profile. The public
/// fixtures' modules are held to the same on every committed profile where their golden cells
/// are built (`golden_hashes::cell`).
#[test]
fn no_wide_integer_lane_crosses_a_bitcast_into_32_bit_lanes() {
    let leaves = [("load_long", "i64", 8u32), ("load_long2", "<2 x i64>", 16)];
    let casts = [
        ("cast_ulong_uint2", "i64", "<2 x i32>", 8u32),
        ("cast_long2_int4", "<2 x i64>", "<4 x i32>", 16),
        ("cast_ulong_float2", "i64", "<2 x float>", 8),
        ("cast_long2_float4", "<2 x i64>", "<4 x float>", 16),
    ];
    let mut texts: Vec<(&str, String)> = Vec::new();
    for (name, ty, unit) in leaves {
        let k = LeafKernel {
            name,
            ty,
            bytes: unit,
            align: unit,
            store: None,
        };
        texts.push((name, leaf_kernel(&k)));
        texts.push((name, leaf_kernel_in(&k, unit)));
    }
    for (name, from, to, unit) in casts {
        let body = format!(
            "  %v = load {from}, ptr addrspace(1) %p, align {unit}\n  %w = bitcast {from} %v to {to}\n  store {to} %w, ptr addrspace(1) %1, align 16\n"
        );
        texts.push((
            name,
            format!(
                "{HEADER}define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2) {{\nentry:\n  %o = load i32, ptr addrspace(1) %2, align 4\n  %p = getelementptr i8, ptr addrspace(1) %0, i32 %o\n{body}  ret void\n}}\n\n{}",
                meta(name)
            ),
        ));
    }
    for (what, p) in profiles() {
        for (name, text) in &texts {
            let bc = llvm_assemble_text(text);
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what} {name}: {e}"));
            assert_eq!(
                wide_lane_bitcasts(&a.module.words),
                0,
                "{what} {name}: a bitcast of 64-bit integer lanes into 32-bit lanes"
            );
        }
    }
}

/// The check of [`sixteen_byte_leaves_move_as_one_uvec4`] and
/// [`eight_byte_leaves_move_as_one_uvec2`] over `kernels`, all `unit` bytes (8 or 16), at
/// `residuals`.
fn leaves_move_as_one_vector(kernels: &[LeafKernel], unit: u32, residuals: &[u32]) {
    const OP_STORE: u16 = crate::spv::Op::Store as u16;
    let words = (unit / 4) as usize;
    for (what, p) in profiles() {
        for k in kernels {
            for units in [true, false] {
                let what = format!("{what} {} units={units}", k.name);
                let text = if units {
                    leaf_kernel_in(k, unit)
                } else {
                    leaf_kernel(k)
                };
                let bc = llvm_assemble_text(&text);
                check_l3(&bc, k.name, &p, &what);
                let (plan, m) =
                    typed_module(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let vec = units && k.align >= unit;
                // A load kernel stores the loaded leaf to `out` at alignment 16, at offset 0 of a
                // buffer whose bind offset is a multiple of `unit` where it is a `uint2` or
                // `uint4` buffer. A slot reached at its device address has no view.
                let viewed = usize::from(p.binds_kernel_buffers());
                assert_eq!(
                    views_of(&m, 0),
                    viewed * if vec { 2 } else { 1 },
                    "{what}: views of data"
                );
                assert_eq!(
                    views_of(&m, 1),
                    viewed
                        * match (&k.store, units) {
                            (Some(_), _) => 0,
                            (None, true) => 2,
                            (None, false) => 1,
                        },
                    "{what}: views of out"
                );
                let a = compile(&bc, k.name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let native_halves = k.ty.contains("half") && device_nan_bits(&a);
                let stores = opcodes(&a.module.words)
                    .iter()
                    .filter(|o| **o == OP_STORE)
                    .count();
                // A slot reached at its device address moves the leaf as one value.
                let want = match (&k.store, units) {
                    _ if !p.binds_kernel_buffers() => 1,
                    (Some(_), _) if !vec => words,
                    (None, false) => words,
                    _ => 1,
                };
                assert_eq!(stores, want, "{what}: stores");
                let data = pattern(48);
                // A `uint2` or `uint4` buffer is bound at a multiple of its size.
                let residuals = residuals.iter().filter(|r| !units || *r % unit == 0);
                for &r in residuals {
                    for desc in (0..=48 / unit).map(|i| i * unit) {
                        let o = desc.wrapping_sub(r);
                        let o = if units { o / unit } else { o };
                        let mut params = vec![0u8; 16];
                        params[..4].copy_from_slice(&o.to_le_bytes());
                        let res = Resources {
                            buffers: vec![
                                Buffer {
                                    slot: Some(buffer_slot(0)),
                                    address: None,
                                    bytes: data.clone(),
                                },
                                bound(1, 0, &[0; 32], 0),
                                bound(2, 0, &params, 0),
                            ],
                            push: push_bytes(&plan, &[(0, r)]),
                            spec: Default::default(),
                        };
                        let res = super::identity_harness::bind_plan_at(
                            &plan,
                            res,
                            &BTreeMap::new(),
                            &[(0, r)],
                        );
                        let res = super::identity_harness::with_zero(&plan, res);
                        let out = run(&m, &Config::default(), res)
                            .unwrap_or_else(|e| panic!("{what} r={r:#x} desc={desc}: {e:?}"));
                        let at = desc as usize;
                        let n = unit as usize;
                        let inb = at + n <= data.len();
                        match &k.store {
                            None => {
                                let want: Vec<u8> = if inb {
                                    data[at..at + n].to_vec()
                                } else {
                                    vec![0; n]
                                };
                                assert_eq!(out.buffers[1][..n], want[..], "{what} r={r:#x} {desc}");
                            }
                            Some((_, bytes)) => {
                                let mut want = data.clone();
                                if inb {
                                    want[at..at + n].copy_from_slice(bytes);
                                }
                                if native_halves {
                                    assert!(
                                        same_halves(&out.buffers[0], &want),
                                        "{what} r={r:#x} {desc}: {:?}",
                                        out.buffers[0]
                                    );
                                } else {
                                    assert_eq!(out.buffers[0], want, "{what} r={r:#x} {desc}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Rows of 21 `float`s, one thread a row, each row written as four `float4`s and five `float`s as
/// Apple's compiler emits `device float4 *v = (device float4 *)(out + 21 * p); v[i] = float4(p, 4i,
/// 4i + 1, 4i + 2)` and `out[21 * p + c] = c` (its loops kept): row `p` starts at byte `84 p`, so 3
/// rows in 4 start 4, 8 or 12 bytes past a multiple of 16, while the vectors' AIR says `align 16`.
const FLOAT4_ROWS: &str = r#"define void @float4_rows(ptr addrspace(1) noundef "air-buffer-no-alias" %0, i32 noundef %1) {
entry:
  %r = mul i32 %1, 21
  %rz = zext i32 %r to i64
  %row = getelementptr inbounds float, ptr addrspace(1) %0, i64 %rz
  %pf = tail call fast float @air.convert.f.f32.u.i32(i32 %1)
  %v0 = insertelement <4 x float> undef, float %pf, i64 0
  br label %vectors

vectors:
  %i = phi i32 [ 0, %entry ], [ %in, %vectors ]
  %f = shl nuw nsw i32 %i, 2
  %f1 = tail call fast float @air.convert.f.f32.u.i32(i32 %f)
  %v1 = insertelement <4 x float> %v0, float %f1, i64 1
  %g = or i32 %f, 1
  %g1 = tail call fast float @air.convert.f.f32.u.i32(i32 %g)
  %v2 = insertelement <4 x float> %v1, float %g1, i64 2
  %h = or i32 %f, 2
  %h1 = tail call fast float @air.convert.f.f32.u.i32(i32 %h)
  %v3 = insertelement <4 x float> %v2, float %h1, i64 3
  %iz = zext i32 %i to i64
  %at = getelementptr inbounds <4 x float>, ptr addrspace(1) %row, i64 %iz
  store <4 x float> %v3, ptr addrspace(1) %at, align 16
  %in = add nuw nsw i32 %i, 1
  %vdone = icmp eq i32 %in, 4
  br i1 %vdone, label %scalars, label %vectors

scalars:
  %c = phi i32 [ 16, %vectors ], [ %cn, %scalars ]
  %cf = tail call fast float @air.convert.f.f32.u.i32(i32 %c)
  %e = add i32 %c, %r
  %ez = zext i32 %e to i64
  %ep = getelementptr inbounds float, ptr addrspace(1) %0, i64 %ez
  store float %cf, ptr addrspace(1) %ep, align 4
  %cn = add nuw nsw i32 %c, 1
  %sdone = icmp eq i32 %cn, 21
  br i1 %sdone, label %exit, label %scalars

exit:
  ret void
}

declare float @air.convert.f.f32.u.i32(i32)

!air.kernel = !{!9}
!air.version = !{!17}
!air.language_version = !{!18}
!9 = !{ptr @float4_rows, !10, !11}
!10 = !{}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!13 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!17 = !{i32 2, i32 8, i32 0}
!18 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// `float4`s at their own indices, `v[p] = float4(p, 1, 2, 3)` over a `device float4 *`: every
/// offset a multiple of 16, as the binding's is.
const FLOAT4_GRID: &str = r#"define void @float4_grid(ptr addrspace(1) noundef "air-buffer-no-alias" %0, i32 noundef %1) {
entry:
  %pf = tail call fast float @air.convert.f.f32.u.i32(i32 %1)
  %v = insertelement <4 x float> <float undef, float 1.0, float 2.0, float 3.0>, float %pf, i64 0
  %iz = zext i32 %1 to i64
  %at = getelementptr inbounds <4 x float>, ptr addrspace(1) %0, i64 %iz
  store <4 x float> %v, ptr addrspace(1) %at, align 16
  ret void
}

declare float @air.convert.f.f32.u.i32(i32)

!air.kernel = !{!9}
!air.version = !{!17}
!air.language_version = !{!18}
!9 = !{ptr @float4_grid, !10, !11}
!10 = !{}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"v"}
!13 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!17 = !{i32 2, i32 8, i32 0}
!18 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Eight threads, one threadgroup: the spec the interpreter runs a kernel's grid of 8 at.
pub(super) fn eight_threads() -> BTreeMap<SpecKey, u64> {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([8, 1, 1]));
    spec
}

/// A `float4` whose address is a multiple of 4 and not of 16 is read and written at that address,
/// whatever the `align 16` its AIR states: Metal's answer for [`FLOAT4_ROWS`] over 8 threads on an
/// Apple M3 Max (`probes/vector_access_placement.m` in the conformance crate) is every row exact,
/// `p 0 1 2 p 4 5 6 p 8 9 10 p 12 13 14 16 17 18 19 20`. Nothing proves those offsets multiples of
/// 16 (the row's stride is 84 bytes and its buffer a `float` buffer, bound at any multiple of 4), so
/// the slot has no `uvec4` view and the vectors move as words, at residuals 0 and 4, on every tested
/// profile. Where the offsets are proven multiples of 16 ([`FLOAT4_GRID`], a
/// `float4` buffer at its own indices) the vector is one element of the slot's `uvec4` view.
#[test]
fn a_float4_aligned_only_to_its_lanes_is_placed_at_its_address() {
    let (rows, grid) = (
        llvm_assemble_text(&format!("{HEADER}{FLOAT4_ROWS}")),
        llvm_assemble_text(&format!("{HEADER}{FLOAT4_GRID}")),
    );
    let metal: Vec<f32> = (0..8u32)
        .flat_map(|p| {
            let p = p as f32;
            let mut row = Vec::new();
            for i in 0..4u32 {
                let f = (4 * i) as f32;
                row.extend([p, f, f + 1.0, f + 2.0]);
            }
            row.extend((16..21).map(|c| c as f32));
            row
        })
        .collect();
    for (what, p) in profiles() {
        check_l3(&rows, "float4_rows", &p, &what);
        let (plan, m) =
            typed_module(&rows, "float4_rows", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        for r in [0u32, 4] {
            let res = Resources {
                buffers: vec![bound(0, r, &[0xEE; 8 * 84], 0xEE)],
                push: push_bytes(&plan, &[(0, r)]),
                spec: eight_threads(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out =
                run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what} r={r}: {e:?}"));
            let got: Vec<f32> = out.buffers[0][r as usize..r as usize + 8 * 84]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect();
            assert_eq!(got, metal, "{what} r={r}");
        }
        let viewed = usize::from(p.binds_kernel_buffers());
        assert_eq!(views_of(&m, 0), viewed, "{what}: views of the rows");
        check_l3(&grid, "float4_grid", &p, &what);
        let (plan, m) =
            typed_module(&grid, "float4_grid", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(views_of(&m, 0), 2 * viewed, "{what}: views of the grid");
        for r in [0u32, 16] {
            let res = Resources {
                buffers: vec![bound(0, r, &[0xEE; 8 * 16], 0xEE)],
                push: push_bytes(&plan, &[(0, r)]),
                spec: eight_threads(),
            };
            let res =
                super::identity_harness::bind_plan_at(&plan, res, &BTreeMap::new(), &[(0, r)]);
            let res = super::identity_harness::with_zero(&plan, res);
            let out =
                run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what} r={r}: {e:?}"));
            let got: Vec<f32> = out.buffers[0][r as usize..r as usize + 8 * 16]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect();
            let want: Vec<f32> = (0..8u32).flat_map(|p| [p as f32, 1.0, 2.0, 3.0]).collect();
            assert_eq!(got, want, "{what} r={r}");
        }
    }
}
