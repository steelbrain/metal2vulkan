//! Metal 4.1's reads through a sampler (`read(sampler s, coord[, offset][, lod])`, MSL 4.1 §6.13,
//! `lower::texture::Through`) on the CPU interpreter's image model, against what the M3 Max
//! measured (`lower::texture`'s module docs): the level a mip filter takes, zero past the level or
//! layer, the edge or the border texel per axis, a texture buffer's first texel, through
//! constexpr samplers of each state family (the owned fixture `engine/kernel_read_through`) and
//! runtime samplers of several words, with the border texels of a four-channel format and of a
//! one-channel one.

use super::*;
use crate::metal::sampler::{border_texels, SamplerWord};
use crate::metal::TextureSwizzleChannels;

/// What a row of a read through a sampler hands back.
#[derive(Clone, Copy, Debug)]
enum Want {
    /// The texel at `(level, layer, sample, xyz)`.
    At(At),
    /// Zero in every lane: a level or layer outside the texture.
    Zero,
    /// The border texel for border color `b` (`MTLSamplerBorderColor`'s value).
    Border(u32),
    /// A plain read's out-of-bounds texel, zero with the format's alpha: a sample index outside.
    Oob,
}

/// A kernel reading through a sampler: its texture (extent, layers, levels, samples), whether it
/// is a texel buffer, its output, the runtime sampler word bound at `[[sampler(0)]]` where it
/// reads through one, and its rows.
struct Case {
    entry: &'static str,
    texel: Texel,
    shape: ([u32; 3], u32, u32, u32),
    buffer: bool,
    out: Out,
    word: Option<u32>,
    rows: Vec<([u32; 4], Want)>,
}

const SAMPLER: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Sampler,
    index: 0,
};

/// A runtime sampler's word ([`SamplerWord`]) of address modes `modes` (`s`, `t`, `r`, each
/// `MTLSamplerAddressMode`'s value), border color `border`, and mip filter `mip`.
fn word(modes: [u32; 3], border: u32, mip: u32) -> u32 {
    let mut w = mip << SamplerWord::MIP_FILTER_SHIFT | border << SamplerWord::BORDER_SHIFT;
    for (m, shift) in modes.into_iter().zip(SamplerWord::ADDRESS_SHIFT) {
        w |= m << shift;
    }
    w
}

const EDGE: u32 = 0;
const MIRROR_CLAMP: u32 = 1;
const REPEAT: u32 = 2;
const ZERO: u32 = 4;
const BORDER: u32 = 5;
const TB: u32 = 0;
const OB: u32 = 1;
const OW: u32 = 2;

impl Case {
    /// Run on every profile, through a texture of a four-channel format and one of a
    /// one-channel format, each word carrying its border texels and its out-of-bounds alpha
    /// (`TextureWord`), and check Metal's result; returns the classes it ran on.
    fn check(&self, bc: &[u8]) -> Vec<Class> {
        let (four, one) = match self.texel {
            Texel::Float => (PixelFormat::RGBA32Float, PixelFormat::R32Float),
            Texel::Int => (PixelFormat::RGBA32Sint, PixelFormat::R32Sint),
        };
        let formats = [(four, 0), (one, self.texel.one())].map(|(pf, alpha)| {
            let bits = border_texels(pf, TextureSwizzleChannels::DEFAULT).expect("border texels");
            (bits, alpha, identity_harness::word(pf))
        });
        let mut ran = Vec::new();
        for (stem, p) in profiles() {
            let Some((plan, m)) = module(bc, self.entry, &stem, &p) else {
                continue;
            };
            let class = class(&p, self.buffer);
            // A read takes the border texels from the texture's resource ID's word, with no fact,
            // through a constexpr sampler and a runtime one alike.
            let fact = RuntimeFact::BorderTexels { slot: TEXTURE };
            assert!(!plan.facts.contains(&fact), "{stem}: {}", self.entry);
            for (bits, alpha, texture) in formats {
                let img = image(self.texel, self.shape, robust(class, alpha));
                let p_rows: Vec<[u32; 4]> = self.rows.iter().map(|(r, _)| *r).collect();
                let mut ids =
                    BTreeMap::from([(TEXTURE, identity_harness::resource_id(0, texture))]);
                if let Some(w) = self.word {
                    ids.insert(SAMPLER, identity_harness::resource_id(0, w));
                }
                let mut res = resources(
                    &plan,
                    &p_rows,
                    self.rows.len() * self.out.len(),
                    self.shape.2,
                    &ids,
                );
                res.spec
                    .insert(SpecKey::OutOfBoundsAlpha(TEXTURE), u64::from(alpha != 0));
                res.spec
                    .insert(SpecKey::BorderTexels(TEXTURE), u64::from(bits));
                let images = bound(&plan, &img);
                let (bufs, _) = run_both(&m, &res, &images, self.rows.len() as u32, &stem);
                let want: Vec<u8> = self
                    .rows
                    .iter()
                    .flat_map(|(_, want)| {
                        let t = match want {
                            Want::At((level, layer, sample, xyz)) => {
                                let i =
                                    img.index(*level, *layer, *sample, *xyz).expect("in bounds");
                                img.texels[i]
                            }
                            Want::Zero => [0; 4],
                            Want::Border(b) => {
                                std::array::from_fn(|c| match bits >> (3 * c as u32 + b) & 1 {
                                    1 => self.texel.one(),
                                    _ => 0,
                                })
                            }
                            Want::Oob => [0, 0, 0, alpha],
                        };
                        self.out.bytes(t)
                    })
                    .collect();
                for (i, (got, want)) in bufs[1]
                    .chunks_exact(self.out.len())
                    .zip(want.chunks_exact(self.out.len()))
                    .enumerate()
                {
                    assert_eq!(
                        got, want,
                        "{stem}: {} row {i} {:?}, border texels {bits:#x}, alpha {alpha:#x}",
                        self.entry, self.rows[i].0
                    );
                }
            }
            ran.push(class);
        }
        ran.sort();
        ran.dedup();
        ran
    }
}

/// The owned fixture `engine/kernel_read_through`'s module, assembled.
fn read_through() -> Option<Vec<u8>> {
    let path = engine_dir().join("kernel_read_through.ll");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    assemble_text("kernel_read_through", &text)
}

/// A 2D texture of two levels, 4 x 4 and 2 x 2.
const PLANE: ([u32; 3], u32, u32, u32) = ([4, 4, 1], 1, 2, 1);

/// Texel `xyz` of level `level` of layer 0.
fn at(level: u32, xyz: [u32; 3]) -> Want {
    Want::At((level, 0, 0, xyz))
}

/// A float 2D read of `rows` through `entry`'s constexpr sampler.
fn plane(entry: &'static str, rows: Vec<([u32; 4], Want)>) -> Case {
    Case {
        entry,
        texel: Texel::Float,
        shape: PLANE,
        buffer: false,
        out: Out::Vec4,
        word: None,
        rows,
    }
}

/// Reads through constexpr samplers of each state family: `repeat` and `mirrored_repeat` (with
/// an offset) read the edge; `clamp_to_zero` and `clamp_to_border` the border texel, per axis
/// (`rt_mixed` borders on `s` alone); without a mip filter a level within the texture reads the
/// base level, under one (nearest or linear) its own; a level past the last reads zero in every
/// lane, the border's color or not; the filter, pixel coordinates and a LOD clamp change nothing.
/// 2D, 2D array (a layer outside reads zero), 3D (`r` borders alone), 1D, `read_write`, texture
/// buffer (an index outside reads the first texel under an edge mode), `int` and `half` texels,
/// and an alpha read alone.
#[test]
fn reads_through_constexpr_samplers_address_by_their_state() {
    let Some(bc) = read_through() else {
        return;
    };
    let cases = [
        plane(
            "rt_repeat",
            vec![
                ([1, 2, 0, 0], at(0, [1, 2, 0])),
                ([int(-1), 5, 0, 0], at(0, [0, 3, 0])),
                ([5, 1, 0, 1], at(0, [3, 1, 0])),
                ([0, 0, 0, 2], Want::Zero),
                ([1, 1, 0, MAX], Want::Zero),
            ],
        ),
        plane(
            "rt_mirrored_offset",
            vec![
                ([1, 1, 0, 0], at(0, [0, 2, 0])),
                ([3, 3, 0, 0], at(0, [1, 3, 0])),
                ([9, int(-9), 0, 1], at(0, [3, 0, 0])),
            ],
        ),
        plane(
            "rt_zero",
            vec![
                ([1, 2, 0, 0], at(0, [1, 2, 0])),
                ([int(-1), 2, 0, 0], Want::Border(TB)),
                ([1, 4, 0, 1], Want::Border(TB)),
                ([3, 3, 0, 1], at(0, [3, 3, 0])),
                ([2, 2, 0, 2], Want::Zero),
                ([9, 2, 0, 2], Want::Zero),
            ],
        ),
        plane(
            "rt_border_ob",
            vec![
                ([4, 0, 0, 0], Want::Border(OB)),
                ([0, 0, 0, 0], at(0, [0, 0, 0])),
                ([int(i32::MIN), 0, 0, 0], Want::Border(OB)),
            ],
        ),
        plane(
            "rt_border_ow",
            vec![
                ([0, int(-1), 0, 0], Want::Border(OW)),
                ([3, 3, 0, 1], at(0, [3, 3, 0])),
                ([int(i32::MAX), 0, 0, 0], Want::Border(OW)),
                ([4, 4, 0, MAX], Want::Zero),
            ],
        ),
        plane(
            "rt_mixed",
            vec![
                ([1, 9, 0, 0], at(0, [1, 3, 0])),
                ([int(-1), 1, 0, 0], Want::Border(OW)),
                ([5, int(-5), 0, 0], Want::Border(OW)),
                ([3, int(-5), 0, 0], at(0, [3, 0, 0])),
            ],
        ),
        plane(
            "rt_mip",
            vec![
                ([3, 3, 0, 1], at(1, [1, 1, 0])),
                ([1, 0, 0, 1], at(1, [1, 0, 0])),
                ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
                ([0, 0, 0, 2], Want::Zero),
            ],
        ),
        plane(
            "rt_mip_zero",
            vec![
                ([1, 1, 0, 1], at(1, [1, 1, 0])),
                ([2, 0, 0, 1], Want::Border(TB)),
                ([3, 3, 0, 0], at(0, [3, 3, 0])),
                ([0, 0, 0, 2], Want::Zero),
            ],
        ),
        plane(
            "rt_filtered",
            vec![
                ([9, 9, 0, 0], at(0, [3, 3, 0])),
                ([1, 1, 0, 1], at(0, [1, 1, 0])),
                ([1, 1, 0, 0], at(0, [1, 1, 0])),
            ],
        ),
        Case {
            entry: "rt_array",
            texel: Texel::Float,
            shape: ([4, 4, 1], 3, 2, 1),
            buffer: false,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([1, 1, 2, 0], Want::At((0, 2, 0, [1, 1, 0]))),
                ([1, 1, 3, 0], Want::Zero),
                ([int(-1), 1, 1, 0], Want::Border(TB)),
                ([1, 1, 1, 1], Want::At((1, 1, 0, [1, 1, 0]))),
                ([1, 1, MAX, 0], Want::Zero),
                ([5, 1, 3, 0], Want::Zero),
            ],
        },
        Case {
            entry: "rt_volume",
            texel: Texel::Float,
            shape: ([4, 4, 4], 1, 2, 1),
            buffer: false,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([int(-1), 9, 2, 0], at(0, [0, 3, 2])),
                ([1, 1, 4, 0], Want::Border(OW)),
                ([1, 1, int(-1), 0], Want::Border(OW)),
                ([1, 1, 1, 1], at(0, [1, 1, 1])),
                ([0, 0, 0, 2], Want::Zero),
            ],
        },
        Case {
            entry: "rt_line",
            texel: Texel::Float,
            shape: ([8, 1, 1], 1, 1, 1),
            buffer: false,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([3, 0, 0, 0], at(0, [3, 0, 0])),
                ([8, 0, 0, 0], Want::Border(TB)),
                ([int(-1), 0, 0, 0], Want::Border(TB)),
            ],
        },
        Case {
            entry: "rt_rw",
            texel: Texel::Float,
            shape: ([4, 4, 1], 1, 1, 1),
            buffer: false,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([1, 1, 0, 0], at(0, [1, 1, 0])),
                ([4, 0, 0, 0], Want::Border(OW)),
                ([0, int(-2), 0, 0], Want::Border(OW)),
            ],
        },
        Case {
            entry: "rt_buffer",
            texel: Texel::Float,
            shape: ([8, 1, 1], 1, 1, 1),
            buffer: true,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([3, 0, 0, 0], at(0, [3, 0, 0])),
                ([8, 0, 0, 0], at(0, [0, 0, 0])),
                ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
                ([MAX, 0, 0, 0], at(0, [0, 0, 0])),
            ],
        },
        Case {
            entry: "rt_buffer_ow",
            texel: Texel::Float,
            shape: ([8, 1, 1], 1, 1, 1),
            buffer: true,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([2, 0, 0, 0], at(0, [2, 0, 0])),
                ([8, 0, 0, 0], Want::Border(OW)),
                ([int(-1), 0, 0, 0], Want::Border(OW)),
            ],
        },
        Case {
            entry: "rt_int",
            texel: Texel::Int,
            shape: PLANE,
            buffer: false,
            out: Out::Vec4,
            word: None,
            rows: vec![
                ([int(-1), 0, 0, 0], Want::Border(OW)),
                ([1, 1, 0, 0], at(0, [1, 1, 0])),
                ([1, 1, 0, 2], Want::Zero),
            ],
        },
        Case {
            entry: "rt_half",
            texel: Texel::Float,
            shape: PLANE,
            buffer: false,
            out: Out::Half4,
            word: None,
            rows: vec![
                ([int(-1), 0, 0, 0], Want::Border(OW)),
                ([1, 1, 0, 0], at(0, [1, 1, 0])),
                ([1, 1, 0, 2], Want::Zero),
            ],
        },
        Case {
            entry: "rt_alpha",
            texel: Texel::Float,
            shape: PLANE,
            buffer: false,
            out: Out::Alpha,
            word: None,
            rows: vec![
                ([int(-1), 0, 0, 0], Want::Border(TB)),
                ([1, 1, 0, 0], at(0, [1, 1, 0])),
                ([1, 1, 0, 2], Want::Zero),
            ],
        },
    ];
    for case in &cases {
        let ran = case.check(&bc);
        assert!(ran.contains(&Class::Shader), "{}: {ran:?}", case.entry);
    }
}

/// Reads through a runtime `[[sampler(n)]]` address by its word (`SamplerWord::READ_STATE`'s
/// fields, the slot's `SamplerState` specialization), one module for every word: its address
/// modes per axis (`mirror_clamp_to_edge` reads the edge), its border color under
/// `clamp_to_zero` too, and its mip filter. A texture buffer's index outside clamps under its
/// `clamp_to_edge` and reads the first texel under the other edge modes.
#[test]
fn reads_through_runtime_samplers_address_by_their_word() {
    let Some(bc) = read_through() else {
        return;
    };
    let arg = |w: u32, rows| Case {
        entry: "rt_arg",
        texel: Texel::Float,
        shape: PLANE,
        buffer: false,
        out: Out::Vec4,
        word: Some(w),
        rows,
    };
    // `rt_arg` reads at the offset (1, -1).
    let cases = [
        arg(
            word([EDGE; 3], TB, 0),
            vec![
                ([3, 1, 0, 0], at(0, [3, 0, 0])),
                ([0, 0, 0, 1], at(0, [1, 0, 0])),
                ([0, 0, 0, 2], Want::Zero),
            ],
        ),
        arg(
            word([ZERO; 3], TB, 0),
            vec![
                ([3, 1, 0, 0], Want::Border(TB)),
                ([1, 2, 0, 0], at(0, [2, 1, 0])),
            ],
        ),
        arg(
            word([BORDER; 3], OW, 0),
            vec![([3, 1, 0, 0], Want::Border(OW)), ([0, 0, 0, 2], Want::Zero)],
        ),
        arg(
            word([ZERO, REPEAT, EDGE], OB, 0),
            vec![
                ([3, 3, 0, 0], Want::Border(OB)),
                ([1, 0, 0, 0], at(0, [2, 0, 0])),
            ],
        ),
        arg(
            word([EDGE; 3], TB, 1),
            vec![
                ([1, 1, 0, 1], at(1, [1, 0, 0])),
                ([0, 1, 0, 0], at(0, [1, 0, 0])),
            ],
        ),
        arg(
            word([MIRROR_CLAMP; 3], OW, 0),
            vec![([3, 1, 0, 0], at(0, [3, 0, 0]))],
        ),
    ];
    for case in &cases {
        let ran = case.check(&bc);
        assert!(
            ran.contains(&Class::Shader),
            "{:#x}: {ran:?}",
            case.word.unwrap_or(0)
        );
    }
    let buffer = |w: u32, rows| Case {
        entry: "rt_arg_buffer",
        texel: Texel::Float,
        shape: ([8, 1, 1], 1, 1, 1),
        buffer: true,
        out: Out::Vec4,
        word: Some(w),
        rows,
    };
    let buffers = [
        buffer(
            word([EDGE; 3], TB, 0),
            vec![
                ([8, 0, 0, 0], at(0, [7, 0, 0])),
                ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
                ([4, 0, 0, 0], at(0, [4, 0, 0])),
            ],
        ),
        buffer(
            word([REPEAT; 3], TB, 0),
            vec![
                ([9, 0, 0, 0], at(0, [0, 0, 0])),
                ([5, 0, 0, 0], at(0, [5, 0, 0])),
            ],
        ),
        buffer(
            word([MIRROR_CLAMP; 3], TB, 0),
            vec![([8, 0, 0, 0], at(0, [0, 0, 0]))],
        ),
        buffer(
            word([ZERO; 3], TB, 0),
            vec![([8, 0, 0, 0], Want::Border(TB))],
        ),
        // A texture buffer's border follows `t`'s mode, and `s`'s `clamp_to_edge` clamps first:
        // the M3's per-axis answers (the conformance case `read-through-buffer`).
        buffer(
            word([BORDER, EDGE, EDGE], OW, 0),
            vec![
                ([8, 0, 0, 0], at(0, [0, 0, 0])),
                ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
            ],
        ),
        buffer(
            word([BORDER, BORDER, EDGE], OW, 0),
            vec![([9, 0, 0, 0], Want::Border(OW))],
        ),
        buffer(
            word([REPEAT, ZERO, REPEAT], OW, 0),
            vec![([int(-1), 0, 0, 0], Want::Border(OW))],
        ),
        buffer(
            word([EDGE, BORDER, BORDER], OW, 0),
            vec![
                ([8, 0, 0, 0], at(0, [7, 0, 0])),
                ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
            ],
        ),
        buffer(
            word([BORDER, REPEAT, BORDER], OW, 0),
            vec![([100, 0, 0, 0], at(0, [0, 0, 0]))],
        ),
    ];
    for case in &buffers {
        let ran = case.check(&bc);
        assert!(
            ran.contains(&Class::Shader),
            "{:#x}: {ran:?}",
            case.word.unwrap_or(0)
        );
    }
    let volume = Case {
        entry: "rt_arg_volume",
        texel: Texel::Float,
        shape: ([4, 4, 4], 1, 2, 1),
        buffer: false,
        out: Out::Vec4,
        word: Some(word([EDGE, EDGE, ZERO], TB, 0)),
        rows: vec![
            ([1, 1, 4, 0], Want::Border(TB)),
            ([9, 1, 1, 0], at(0, [3, 1, 1])),
        ],
    };
    assert!(volume.check(&bc).contains(&Class::Shader));
}

/// The earlier clamp-to-edge reads ([`EDGE_READS`]) under the measured rules: a level past the
/// texture's, or a layer past its layers, reads zero in every lane, not the out-of-bounds texel;
/// a sample index outside is out of bounds as a plain read's; a texture buffer's index outside
/// reads its first texel through the constexpr sampler, checked in the shader on every profile.
#[test]
fn a_clamp_to_edge_read_clamps_its_coordinate_into_the_texture() {
    let Some(bc) = assemble_text("edge_reads", EDGE_READS) else {
        return;
    };
    let case = |entry, texel, shape, rows| Case {
        entry,
        texel,
        shape,
        buffer: false,
        out: Out::Vec4,
        word: None,
        rows,
    };
    let cases = [
        case(
            "edge_2d",
            Texel::Float,
            ([4, 4, 1], 1, 2, 1),
            vec![
                ([1, 2, 0, 0], at(0, [1, 2, 0])),
                ([int(-1), 2, 0, 0], at(0, [0, 2, 0])),
                ([5, int(-3), 0, 0], at(0, [3, 0, 0])),
                ([MAX, 0, 0, 0], at(0, [0, 0, 0])),
                ([int(i32::MIN), 7, 0, 0], at(0, [0, 3, 0])),
                ([int(i32::MAX), 1, 0, 0], at(0, [3, 1, 0])),
                ([5, 5, 1, 0], at(0, [3, 3, 0])),
                ([int(-5), 9, 1, 0], at(0, [0, 3, 0])),
                ([0, 0, 2, 0], Want::Zero),
                ([1, 1, MAX, 0], Want::Zero),
            ],
        ),
        case(
            "edge_2d_offset",
            Texel::Int,
            ([4, 4, 1], 1, 1, 1),
            vec![
                ([2, 0, 0, 0], at(0, [0, 3, 0])),
                ([5, 0, 0, 0], at(0, [3, 3, 0])),
                ([1, int(-3), 0, 0], at(0, [0, 0, 0])),
                ([3, int(-1), 0, 0], at(0, [1, 2, 0])),
                ([MAX, 2, 0, 0], at(0, [0, 3, 0])),
            ],
        ),
        case(
            "edge_dynamic_offset",
            Texel::Float,
            ([4, 4, 1], 1, 1, 1),
            vec![
                ([1, 1, int(-2), 1], at(0, [0, 2, 0])),
                ([3, 0, 7, int(-8)], at(0, [3, 0, 0])),
                ([0, 3, 0, 0], at(0, [0, 3, 0])),
            ],
        ),
        case(
            "edge_2d_array",
            Texel::Int,
            ([4, 4, 1], 3, 2, 1),
            vec![
                ([int(-1), 5, 1, 0], Want::At((0, 1, 0, [0, 3, 0]))),
                ([2, 2, 3, 0], Want::Zero),
                ([9, int(-9), 2, 1], Want::At((0, 2, 0, [3, 0, 0]))),
                ([0, 0, 0, 2], Want::Zero),
                ([1, 1, MAX, 0], Want::Zero),
            ],
        ),
        case(
            "edge_3d",
            Texel::Float,
            ([4, 4, 4], 1, 2, 1),
            vec![
                ([int(-1), 4, 2, 0], at(0, [0, 3, 2])),
                ([7, 7, 7, 1], at(0, [3, 3, 3])),
                ([0, 0, 0, 2], Want::Zero),
            ],
        ),
        case(
            "edge_ms",
            Texel::Float,
            ([4, 4, 1], 1, 1, 4),
            vec![
                ([int(-2), 1, 3, 0], Want::At((0, 0, 3, [0, 1, 0]))),
                ([9, 9, 0, 0], at(0, [3, 3, 0])),
                ([1, 1, 4, 0], Want::Oob),
            ],
        ),
        case(
            "edge_rw",
            Texel::Int,
            ([4, 4, 1], 1, 1, 1),
            vec![
                ([int(-1), int(-1), 0, 0], at(0, [0, 0, 0])),
                ([4, 4, 0, 0], at(0, [3, 3, 0])),
                ([2, 1, 0, 0], at(0, [2, 1, 0])),
            ],
        ),
        case(
            "edge_1d",
            Texel::Float,
            ([8, 1, 1], 1, 1, 1),
            vec![
                ([int(-3), 0, 0, 0], at(0, [0, 0, 0])),
                ([100, 0, 0, 0], at(0, [7, 0, 0])),
                ([5, 0, 0, 0], at(0, [5, 0, 0])),
            ],
        ),
    ];
    for case in &cases {
        assert_eq!(case.check(&bc), ALL, "{}", case.entry);
    }
    // Every kernel links and passes `spirv-val` where it translates.
    let mut validated = 0;
    for (stem, p) in profiles() {
        for entry in cases.iter().map(|c| c.entry).chain(["edge_buffer"]) {
            match compile(&bc, entry, &p) {
                Ok(a) => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
                    validated += 1;
                }
                Err(Error::NeedsInput(_)) => {}
                Err(e) if formatless_read_refused(&e, &p) => {}
                Err(e) => panic!("{stem}: {entry}: {e}"),
            }
        }
    }
    assert!(validated > 0);
    let buffer = Case {
        entry: "edge_buffer",
        texel: Texel::Float,
        shape: ([8, 1, 1], 1, 1, 1),
        buffer: true,
        out: Out::Vec4,
        word: None,
        rows: vec![
            ([3, 0, 0, 0], at(0, [3, 0, 0])),
            ([int(-1), 0, 0, 0], at(0, [0, 0, 0])),
            ([8, 0, 0, 0], at(0, [0, 0, 0])),
            ([int(i32::MIN), 0, 0, 0], at(0, [0, 0, 0])),
        ],
    };
    assert_eq!(buffer.check(&bc), [Class::Shader]);
}

/// Metal 4.1's `sparse_read(sampler s, ...)` through a clamp-to-edge sampler
/// ([`SPARSE_EDGE_READS`]'s `sparse_edge`, its status word observed) reads the texel the same read
/// with its status word unused (`edge_plain`) reads, and its residency is resident at every row:
/// inside the texture, outside it, and at a level past its last, where the texel is zero in every
/// lane. That is the constant resident word (`lower::texture`'s status words), as the M3 Max answers
/// over a texture that is not sparse (the conformance case `sparse-read-through`).
#[test]
fn a_sparse_read_through_a_clamp_to_edge_sampler_reads_its_texel_resident() {
    let Some(bc) = assemble_text("sparse_edge_reads", SPARSE_EDGE_READS) else {
        return;
    };
    let rows = vec![
        ([1, 2, 0, 0], at(0, [1, 2, 0])),
        ([int(-1), 2, 0, 0], at(0, [0, 2, 0])),
        ([5, int(-3), 0, 0], at(0, [3, 0, 0])),
        ([int(i32::MIN), 7, 0, 0], at(0, [0, 3, 0])),
        ([5, 5, 1, 0], at(0, [3, 3, 0])),
        ([0, 0, 2, 0], Want::Zero),
        ([1, 1, MAX, 0], Want::Zero),
    ];
    for (entry, out) in [("sparse_edge", Out::ResidentOne), ("edge_plain", Out::Vec4)] {
        let case = Case {
            entry,
            texel: Texel::Float,
            shape: PLANE,
            buffer: false,
            out,
            word: None,
            rows: rows.clone(),
        };
        assert_eq!(case.check(&bc), ALL, "{entry}");
    }
    // It links and passes `spirv-val` where it translates.
    let mut validated = 0;
    for (stem, p) in profiles() {
        match compile(&bc, "sparse_edge", &p) {
            Ok(a) => {
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: sparse_edge: {e}"));
                validated += 1;
            }
            Err(Error::NeedsInput(_)) => {}
            Err(e) => panic!("{stem}: sparse_edge: {e}"),
        }
    }
    assert!(validated > 0);
}

/// Every read through a sampler translates, links and passes `spirv-val` where it translates:
/// the constexpr, runtime and argument-buffer samplers' (`rt_table`), and an argument buffer's
/// texture's through `clamp_to_zero` (`rt_heap_zero`), `clamp_to_border` with an opaque white
/// border (`rt_heap_ow`) and a runtime sampler (`rt_heap_arg`), whose border texels its resource
/// ID's word holds.
#[test]
fn every_read_through_a_sampler_validates_or_is_refused_typed() {
    let Some(bc) = read_through() else {
        return;
    };
    let entries = [
        "rt_repeat",
        "rt_mirrored_offset",
        "rt_zero",
        "rt_border_ob",
        "rt_border_ow",
        "rt_mixed",
        "rt_mip",
        "rt_mip_zero",
        "rt_filtered",
        "rt_array",
        "rt_volume",
        "rt_line",
        "rt_rw",
        "rt_buffer",
        "rt_buffer_ow",
        "rt_int",
        "rt_half",
        "rt_alpha",
        "rt_arg",
        "rt_arg_buffer",
        "rt_arg_volume",
        "rt_table",
        "rt_heap_zero",
        "rt_heap_ow",
        "rt_heap_arg",
    ];
    let mut validated = 0;
    let mut heap = 0;
    let not_implemented = Unsupported::not_implemented(Feature::ArgumentBufferTextures);
    for (stem, p) in profiles() {
        for entry in entries {
            match compile(&bc, entry, &p) {
                Ok(a) => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
                    validated += 1;
                    heap += usize::from(entry.starts_with("rt_heap"));
                }
                Err(Error::NeedsInput(_)) => {}
                // A device without the descriptor-indexing features a handle heap needs refuses
                // an argument buffer's texture whatever reads it.
                Err(Error::Unsupported(u))
                    if entry.starts_with("rt_heap")
                        && u.feature == Feature::ArgumentBufferTextures
                        && u.needs != not_implemented.needs => {}
                Err(e) if formatless_read_refused(&e, &p) => {}
                Err(e) => panic!("{stem}: {entry}: {e}"),
            }
        }
    }
    assert!(validated > 0);
    assert!(heap > 0, "no argument buffer's texture read validated");
}

/// Metal's border texels per format (`metal::sampler::border_texels`), as the M3 Max read them
/// through `clamp_to_border` and `clamp_to_zero`: the color in the format's channels (a missing
/// red, green or blue 0, a missing alpha 1), `A8Unorm`'s alpha the color's red, a depth format
/// `(b, b, b, 1)`, then the swizzle (`(green, red, one, zero)` of `RGBA32Float` reads opaque white
/// as `(1, 1, 1, 0)` and transparent black as `(0, 0, 1, 0)`).
#[test]
fn border_texels_follow_the_format_and_swizzle() {
    use crate::metal::TextureSwizzle as S;
    // Each color's texel, `[r, g, b, a]` per color (transparent black, opaque black, opaque white).
    let texels = |pf, swizzle| -> [[u32; 4]; 3] {
        let bits = border_texels(pf, swizzle).expect("border texels");
        std::array::from_fn(|b| std::array::from_fn(|c| bits >> (3 * c + b) & 1))
    };
    let plain = TextureSwizzleChannels::DEFAULT;
    let cases = [
        (
            PixelFormat::RGBA32Float,
            [[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]],
        ),
        (
            PixelFormat::R32Float,
            [[0, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 1]],
        ),
        (
            PixelFormat::RG32Float,
            [[0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 0, 1]],
        ),
        (
            PixelFormat::R32Uint,
            [[0, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 1]],
        ),
        (
            PixelFormat::R8Unorm,
            [[0, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 1]],
        ),
        (
            PixelFormat::A8Unorm,
            [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]],
        ),
        (
            PixelFormat::BGRA8Unorm,
            [[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]],
        ),
        (
            PixelFormat::Depth32Float,
            [[0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1]],
        ),
    ];
    for (pf, want) in cases {
        assert_eq!(texels(pf, plain), want, "{pf:?}");
    }
    let swizzled = |r, g, b, a| TextureSwizzleChannels {
        red: r,
        green: g,
        blue: b,
        alpha: a,
    };
    assert_eq!(
        texels(
            PixelFormat::RGBA32Float,
            swizzled(S::Green, S::Red, S::One, S::Zero)
        ),
        [[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 1, 0]]
    );
    assert_eq!(
        texels(
            PixelFormat::R32Float,
            swizzled(S::Red, S::One, S::Red, S::Zero)
        ),
        [[0, 1, 0, 0], [0, 1, 0, 0], [1, 1, 1, 0]]
    );
    // A four-channel format without a swizzle: alpha 1 under opaque black, every channel 1 under
    // opaque white.
    assert_eq!(
        border_texels(PixelFormat::RGBA32Float, plain),
        Some(0b110_100_100_100)
    );
}
