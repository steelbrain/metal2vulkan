//! Functions of Metal's library on the CPU SPIR-V interpreter, each owned fixture's entry against
//! the answers the M3 Max gives, computed here: `ilogb` and `frexp` as Metal 4.1 compiles them
//! (`ilogb_metal41`, `frexp_metal41`), `nextafter` of `half` and `float` (`nextafter_steps`),
//! `simd_vote` and `quad_vote`'s `all()` and `any()` of a mask that is no ballot (`simd_votes`), and
//! the weak compare-exchange of an `atomic<float>` in device, threadgroup and thread memory
//! (`float_compare_exchange`). `llvm-as` assembles each fixture; without it the tests skip visibly.

use crate::pipeline::sym::{ResourceKind, ResourceSlot, SpecKey, Stage};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, profile, typed_module, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// A kernel's dispatch: one threadgroup of `threads` threads.
struct Dispatch<'a> {
    fixture: &'a str,
    entry: &'a str,
    threads: u32,
    /// The words of `[[buffer(i)]]`, in order from 0.
    buffers: &'a [Vec<u32>],
    /// The bytes of `[[threadgroup(0)]]`, where the entry has it.
    threadgroup: Option<u64>,
}

impl Dispatch<'_> {
    /// Checks buffer `output`'s words against `want` on each profile, `row` words a thread.
    fn check(&self, output: usize, row: usize, want: &[u32]) {
        let bc = match llvm_assemble(&engine_dir().join(format!("{}.ll", self.fixture))) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("{}: {why}", self.fixture),
        };
        for stem in ["moltenvk-m3", "runtime-floor", "amd-780m-radv"] {
            let what = format!("{} on {stem}", self.entry);
            let p = profile(stem).expect("profile");
            let artifact = compile(&bc, self.entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&artifact, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (plan, m) =
                typed_module(&bc, self.entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let buffers = (0..).zip(self.buffers).map(|(index, words)| Buffer {
                slot: Some(ResourceSlot {
                    stage: Stage::Kernel,
                    kind: ResourceKind::Buffer,
                    index,
                }),
                address: None,
                bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            });
            let threads = crate::pipeline::threadgroup_constants([self.threads, 1, 1]);
            let memory = self.threadgroup.map(|n| (SpecKey::TgLength(0), n));
            let resources = Resources {
                buffers: buffers.collect(),
                push: vec![0; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
                spec: threads.into_iter().chain(memory).collect(),
            };
            let resources = super::identity_harness::bind(&m, resources, &Default::default());
            let out =
                run(&m, &Config::default(), resources).unwrap_or_else(|e| panic!("{what}: {e}"));
            let got = out.buffers[output].as_chunks::<4>().0.iter();
            let got: Vec<u32> = got.map(|c| u32::from_le_bytes(*c)).collect();
            assert_eq!(got.len(), want.len(), "{what}");
            let rows = got.chunks(row).zip(want.chunks(row));
            for (thread, (got, want)) in rows.enumerate() {
                assert_eq!(
                    got, want,
                    "{what}: thread {thread} got {got:x?}, not {want:x?}"
                );
            }
        }
    }
}

/// 24 values of `float`: zeros, denormals, the smallest normals, one and its neighbour, powers of
/// two, the largest finite values, infinities and NaNs.
const FLOATS: [u32; 24] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    2,
    0x40_0000,
    0x7f_ffff,
    0x80_0000,
    0x8080_0000,
    0xff_ffff,
    0x3f80_0000,
    0x3f7f_ffff,
    0xbf80_0000,
    0x4049_0fdb,
    0x3f00_0000,
    0x4000_0000,
    0x4b80_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_1234,
    0x7f80_0001,
];

/// `frexp` of [`FLOATS`], compiled for Metal 4.1: a mantissa in `[0.5, 1)` of the value's sign and
/// its exponent, a denormal's too; `+0` and 0 for a zero, and an infinity or a NaN itself and 0.
#[test]
fn frexp_of_metal_4_1_keeps_a_denormal() {
    let answer = |x: u32| -> [u32; 2] {
        let (sign, exponent, fraction) = (x & 0x8000_0000, x >> 23 & 0xff, x & 0x7f_ffff);
        match (exponent, fraction) {
            (0, 0) => [0, 0],
            (0, _) => {
                let top = fraction.ilog2();
                let kept = fraction << (23 - top) & 0x7f_ffff;
                [sign | 0x3f00_0000 | kept, (top as i32 - 148) as u32]
            }
            (0xff, _) => [x, 0],
            _ => [sign | 0x3f00_0000 | fraction, exponent.wrapping_sub(126)],
        }
    };
    let want: Vec<u32> = FLOATS
        .iter()
        .flat_map(|&x| [answer(x), answer(x)].concat())
        .collect();
    Dispatch {
        fixture: "frexp_metal41",
        entry: "frexp_float",
        threads: FLOATS.len() as u32,
        buffers: &[FLOATS.to_vec(), vec![0; want.len()]],
        threadgroup: None,
    }
    .check(1, 4, &want);
}

/// `ilogb` of [`FLOATS`] and of 24 values of `half`, compiled for Metal 4.1: an unbiased exponent,
/// a denormal's too; `INT_MIN` for a zero and a NaN, `INT_MAX` for an infinity.
#[test]
fn ilogb_of_metal_4_1_is_the_unbiased_exponent() {
    let half = [
        0, 0x8000, 1, 0x8001, 2, 0x200, 0x3ff, 0x400, 0x8400, 0x7ff, 0x3c00, 0x3bff, 0xbc00,
        0x4248, 0x3800, 0x4000, 0x7801, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe12, 0x7c01,
    ];
    let of_float = |x: u32| match (x >> 23 & 0xff, x & 0x7f_ffff) {
        (0, 0) => i32::MIN,
        (0, fraction) => fraction.ilog2() as i32 - 149,
        (0xff, 0) => i32::MAX,
        (0xff, _) => i32::MIN,
        (exponent, _) => exponent as i32 - 127,
    };
    let of_half = |x: u32| match (x >> 10 & 0x1f, x & 0x3ff) {
        (0, 0) => i32::MIN,
        (0, mantissa) => mantissa.ilog2() as i32 - 24,
        (0x1f, 0) => i32::MAX,
        (0x1f, _) => i32::MIN,
        (exponent, _) => exponent as i32 - 15,
    };
    for (entry, inputs, answers) in [
        ("ilogb_float", FLOATS, FLOATS.map(of_float)),
        ("ilogb_half", half, half.map(of_half)),
    ] {
        let want: Vec<u32> = answers.iter().flat_map(|&n| [n as u32; 4]).collect();
        Dispatch {
            fixture: "ilogb_metal41",
            entry,
            threads: inputs.len() as u32,
            buffers: &[inputs.to_vec(), vec![0; want.len()]],
            threadgroup: None,
        }
        .check(1, 4, &want);
    }
}

/// `nextafter(x, y)`'s bits, a format's sign bit being `sign`, its infinity `inf` and its answer to
/// a NaN `quiet`.
fn next_after(x: u32, y: u32, sign: u32, inf: u32, quiet: u32) -> u32 {
    let (ax, ay) = (x & (sign - 1), y & (sign - 1));
    let place = |v: u32, magnitude: u32| match v & sign {
        0 => i64::from(magnitude),
        _ => -i64::from(magnitude),
    };
    let (from, to) = (place(x, ax), place(y, ay));
    if ax > inf || ay > inf {
        return quiet;
    }
    if from == to {
        return y;
    }
    match from + (to - from).signum() {
        0 => x & sign,
        n if n < 0 => sign | n.unsigned_abs() as u32,
        n => n as u32,
    }
}

/// `nextafter` between every ordered pair of sixteen edges of `float` and of `half`: a scalar's,
/// and two lanes of a vector's, the pair in either order.
#[test]
fn nextafter_steps_the_bits_toward_the_other_value() {
    let edges = |sign: u32, one_exponent: u32, inf: u32, pi: u32| {
        let normal = inf.isolate_lowest_one();
        let quiet = inf | normal >> 1;
        let one = one_exponent * normal;
        [
            0,
            sign,
            1,
            sign | 1,
            normal - 1,
            normal,
            sign | normal,
            one,
            one - 1,
            sign | one,
            inf - 1,
            sign | (inf - 1),
            inf,
            sign | inf,
            quiet,
            pi,
        ]
    };
    for (entry, sign, one_exponent, inf, pi) in [
        (
            "nextafter_float",
            0x8000_0000,
            127,
            0x7f80_0000,
            0x4049_0fdb,
        ),
        ("nextafter_half", 0x8000, 15, 0x7c00, 0x4248),
    ] {
        let edges = edges(sign, one_exponent, inf, pi);
        let quiet = edges[14];
        let pairs = edges.iter().flat_map(|&x| edges.map(|y| [x, y]));
        let pairs: Vec<[u32; 2]> = pairs.collect();
        let answer = |&[x, y]: &[u32; 2]| {
            let forth = next_after(x, y, sign, inf, quiet);
            [forth, forth, next_after(y, x, sign, inf, quiet), 0]
        };
        let want: Vec<u32> = pairs.iter().flat_map(answer).collect();
        Dispatch {
            fixture: "nextafter_steps",
            entry,
            threads: pairs.len() as u32,
            buffers: &[pairs.concat(), vec![0; want.len()]],
            threadgroup: None,
        }
        .check(1, 4, &want);
    }
}

/// A vote of a mask that is no ballot is of the mask's low 32 bits, or a quad's of its low 4,
/// whichever threads ask.
#[test]
fn a_masks_vote_is_of_its_groups_bits_alone() {
    let masks: [u64; 8] = [
        0,
        1,
        0x1_0000_0010,
        0xffff_ffff,
        u64::MAX,
        0xff,
        0xffff_fffe,
        0xffff_ffff_0000_0000,
    ];
    let threads = 64;
    let flags: Vec<u32> = (0..threads)
        .map(|i| u32::from(i < 8 || [33, 35, 36].contains(&i)))
        .collect();
    let answer = (0..).zip(masks).fold(0, |word, (k, mask)| {
        let (simd, quad) = (mask as u32, mask as u32 & 0xf);
        let votes = [simd == u32::MAX, simd != 0, quad == 0xf, quad != 0];
        let bits = (0..).zip(votes).map(|(n, v)| u32::from(v) << (8 * n + k));
        word | bits.sum::<u32>()
    });
    let want: Vec<u32> = flags.iter().flat_map(|&f| [answer, f * answer]).collect();
    let words = masks.iter().flat_map(|&m| [m as u32, (m >> 32) as u32]);
    Dispatch {
        fixture: "simd_votes",
        entry: "simd_votes",
        threads,
        buffers: &[words.collect(), flags, vec![0; want.len()]],
        threadgroup: None,
    }
    .check(2, 2, &want);
}

/// A weak compare-exchange of an `atomic<float>` compares the bits: `-0` is not `+0`, and a NaN is
/// itself. The expected value then holds what the atomic held.
#[test]
fn a_float_compare_exchange_compares_the_bits() {
    let values: [u32; 8] = [
        0,
        0x8000_0000,
        1,
        0x3f80_0000,
        0x3f80_0001,
        0x7f80_0000,
        0x7fc0_0000,
        0x7fc0_0001,
    ];
    let desired = 0x4049_0fdb;
    let pairs = values.iter().flat_map(|&x| values.map(|y| [x, y]));
    let pairs: Vec<[u32; 2]> = pairs.collect();
    let rows: Vec<u32> = pairs.iter().flat_map(|&[x, y]| [x, y, desired]).collect();
    let answer = |&[x, y]: &[u32; 2]| match x == y {
        true => [1, x, desired],
        false => [0, x, x],
    };
    let want: Vec<u32> = pairs.iter().flat_map(answer).collect();
    let (atomics, out) = (vec![0; pairs.len()], vec![0; want.len()]);
    let threads = pairs.len() as u32;
    let dispatch = |entry, buffers, threadgroup| Dispatch {
        fixture: "float_compare_exchange",
        entry,
        threads,
        buffers,
        threadgroup,
    };
    let device = [rows.clone(), atomics, out.clone()];
    dispatch("float_compare_exchange_device", &device, None).check(2, 3, &want);
    let bytes = Some(u64::from(4 * threads));
    let own = [rows, out];
    dispatch("float_compare_exchange_threadgroup", &own, bytes).check(1, 3, &want);
    dispatch("float_compare_exchange_thread", &own, None).check(1, 3, &want);
}
