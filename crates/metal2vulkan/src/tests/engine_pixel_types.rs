//! The pixel data types of 8, 16 and 64 bits in device memory (`r8unorm`, `rg8unorm`, `r16unorm`,
//! `rgba16unorm` and their `snorm` forms): each load answers its codes over the format's scale and
//! each store the nearest code, at the pixel's own bytes, an odd address among them.
//!
//! The kernels (`engine/kernel_pixel_types_narrow_wide.ll`) pass L3 on every committed profile and
//! run on the CPU interpreter on the tested ones. `llvm-as` assembles the fixture; without it the
//! test skips visibly.

use std::collections::BTreeMap;

use crate::lower::arith::legal::f16_to_f64;
use crate::lower::arith::legal::f64_to_f16;
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, profile, typed_module, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::committed_profiles;

/// Threads, one row each.
const ROWS: usize = 16;

/// The channels of one row: the width of each, `r8`, `rg8`, `r16` and `rgba16` in turn.
const WIDTHS: [u32; 8] = [8, 8, 8, 16, 16, 16, 16, 16];

/// The largest code of a channel of `w` bits.
fn scale(w: u32, signed: bool) -> f64 {
    f64::from((1u32 << (w - u32::from(signed))) - 1)
}

/// The code of channel `c` in row `row`, sign-extended where `signed`: the ends of the range in
/// the first rows, then codes spread over it.
fn code(row: usize, c: usize, signed: bool) -> i32 {
    let w = WIDTHS[c];
    let bits = match row {
        0 => 0,
        1 => u32::MAX,
        2 => 1 << (w - 1),
        3 => (1 << (w - 1)) - 1,
        _ => (row as u32 * 0x1357 + c as u32 * 0x2B).wrapping_mul(0x9E37),
    } & ((1 << w) - 1);
    if signed {
        (bits << (32 - w)) as i32 >> (32 - w)
    } else {
        bits as i32
    }
}

/// The pixels of eight channels' codes, at a row's offsets: `r8` at 0, `rg8` at 1, `r16` at 4 and
/// `rgba16` at 6.
fn pixels(codes: &[i32]) -> [u8; 14] {
    let mut out = [0xAB; 14];
    for (c, at) in [0, 1, 2, 4, 6, 8, 10, 12].into_iter().enumerate() {
        let n = WIDTHS[c] as usize / 8;
        out[at..at + n].copy_from_slice(&codes[c].to_le_bytes()[..n]);
    }
    out
}

/// The nearest `half` to `v`, as a `float`.
fn half(v: f32) -> f32 {
    f16_to_f64(f64_to_f16(f64::from(v))) as f32
}

/// The rows of the source buffer, and the rows the kernel writes for them.
fn rows(signed: bool) -> (Vec<u8>, Vec<u8>) {
    let (mut source, mut want) = (Vec::new(), Vec::new());
    for row in 0..ROWS {
        let codes: Vec<i32> = (0..8).map(|c| code(row, c, signed)).collect();
        source.extend(pixels(&codes));
        source.extend([0; 2]);
        for (c, w) in WIDTHS.iter().enumerate() {
            let v = (f64::from(codes[c]) / scale(*w, signed)).max(-1.0) as f32;
            // `r8` and `rg8` load as `half`.
            let v = if c < 3 { half(v) } else { v };
            want.extend(v.to_le_bytes());
        }
        // The values stored: one past each end, else a fifth of a code above a code of 8 bits
        // (exact for no channel, a tie for none).
        let values = [0, 1, 2, 3].map(|c| match (row, c) {
            (0, _) => 2.0,
            (1, _) => -2.0,
            _ => ((f64::from(code(row, 2 - c.min(2), signed)) + 0.2) / scale(8, signed)) as f32,
        });
        source.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let of = |v: f32, w: u32| {
            let low = if signed { -1.0 } else { 0.0 };
            (f64::from(v).clamp(low, 1.0) * scale(w, signed)).round_ties_even() as i32
        };
        let [x, y, z, w] = values;
        let stored = [
            of(half(x), 8),
            of(half(y), 8),
            of(half(z), 8),
            of(w, 16),
            of(w, 16),
            of(z, 16),
            of(y, 16),
            of(x, 16),
        ];
        want.extend(pixels(&stored));
        want.extend([0xAB; 2]);
    }
    (source, want)
}

#[test]
fn pixels_of_8_16_and_64_bits_load_and_store_in_device_memory() {
    let bc = match llvm_assemble(&engine_dir().join("kernel_pixel_types_narrow_wide.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("kernel_pixel_types_narrow_wide: {e:?}"),
    };
    let kernels = [("pixel_types_unorm", false), ("pixel_types_snorm", true)];
    for (name, _) in kernels {
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
    for (name, signed) in kernels {
        let (source, want) = rows(signed);
        for stem in ["moltenvk-m3", "lavapipe", "amd-780m-radv"] {
            let what = format!("{name} on {stem}");
            let p = profile(stem).expect("profile");
            let (plan, m) = typed_module(&bc, name, &p).expect("plan");
            let slot = |index| ResourceSlot {
                stage: Stage::Kernel,
                kind: ResourceKind::Buffer,
                index,
            };
            let buffer = |index, bytes| Buffer {
                slot: Some(slot(index)),
                address: None,
                bytes,
            };
            let mut spec = BTreeMap::new();
            spec.extend(crate::pipeline::threadgroup_constants([ROWS as u32, 1, 1]));
            let res = Resources {
                buffers: vec![buffer(0, source.clone()), buffer(1, vec![0xAB; want.len()])],
                push: vec![0; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
                spec,
            };
            let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
            let out = run(&m, &Config::default(), res).unwrap_or_else(|e| panic!("{what}: {e}"));
            for (row, (got, want)) in (out.buffers[1].chunks(48)).zip(want.chunks(48)).enumerate() {
                assert_eq!(got, want, "{what}: row {row}");
            }
        }
    }
}
