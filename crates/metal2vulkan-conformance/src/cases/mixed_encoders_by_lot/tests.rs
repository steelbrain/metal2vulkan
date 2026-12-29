//! What the rows reach, and the arithmetic of the numbers they hold.

use super::held::{half, whole};
use super::table::shown;
use super::*;
use metal2vulkan::metal::{CompareFunction, StencilOperation};
use std::collections::BTreeMap;

#[test]
fn a_16_bit_float_s_whole_number_is_read_back() {
    for number in (0..2048).chain([2048, 4094, 65504]) {
        assert_eq!(
            half(number).and_then(|bits| whole(bits.into())),
            Some(number)
        );
    }
    assert_eq!([half(2049), half(65505), half(1 << 16)], [None; 3]);
    // A half, infinity and -1.
    assert_eq!([0x3800, 0x7c00, 0xbc00].map(whole), [None; 3]);
}

/// Each of `must` is among what was `met`.
fn all_met(met: &BTreeMap<String, u32>, must: impl IntoIterator<Item = String>) {
    let missing: Vec<String> = (must.into_iter())
        .filter(|what| !met.contains_key(what))
        .collect();
    assert!(missing.is_empty(), "no row has {missing:?}: {met:#?}");
}

/// The rows reach every command with every kind of source and target, each action and each
/// blend, and most of what they leave is known. No draw reads a texture its pass has a colour
/// target in.
#[test]
fn the_rows_reach_every_command() {
    let met = reached(COLORS);
    let mut all = Vec::new();
    let mut must = |what: String| all.push(what);
    for kind in 0..8 {
        must(format!("draw of {kind}"));
        must(format!("kernel of {kind}"));
    }
    for kind in 1..8 {
        must(format!("kernel into {kind}"));
    }
    for format in 0..FORMATS.len() {
        for load in ["Load", "Clear", "DontCare"] {
            must(format!("{format} {load} true"));
        }
        must(format!("target {}", 1 + format));
        must(format!("target {}", 4 + format));
    }
    for blend in 0..BLENDS.len() {
        must(format!("blend {blend}"));
    }
    for texture in 0..=LOOSE {
        must(format!("rows {texture} true"));
        must(format!("rows {texture} false"));
        must(format!("across {texture}"));
    }
    for what in [
        "target of 3",
        "target of 4",
        "anew Texture",
        "anew Buffer",
        "masked true",
        "keeps true",
        "concurrent true",
        "concurrent false",
        "bytes",
        "fill",
        "mipmaps 0",
        "mipmaps 1",
        "host 0",
        "host 2",
    ] {
        must(what.into());
    }
    all_met(&met, all);
    assert!(!met.contains_key("own texture true"), "{met:#?}");
}

/// The rows with depths reach each action on a depth and on a stencil, each
/// comparison and each operation, and draws that read either; and those of the four cases that have
/// depths, dispatches that do.
#[test]
fn the_rows_with_depths_reach_every_test() {
    let met = reached(DEEP);
    let mut must: Vec<String> = Vec::new();
    for plane in ["depth", "stencil"] {
        for load in ["Load", "Clear", "DontCare"] {
            must.push(format!("{plane} {load} true"));
        }
        for compare in CompareFunction::ALL {
            must.push(format!("{plane} {compare:?}"));
        }
        must.push(format!("{plane} Load false"));
    }
    for operation in StencilOperation::ALL {
        must.push(format!("operation {operation:?}"));
    }
    must.extend([8, 9].map(|kind| format!("draw of {kind}")));
    must.extend([DEPTH, BOTH, STENCIL].map(|texture| format!("draw of texture {texture}")));
    let read = ([8, 9].map(|kind| format!("kernel of {kind}")).into_iter())
        .chain([DEPTH, STENCIL].map(|texture| format!("kernel of texture {texture}")));
    all_met(&reached_by(&[DEEP, OWN, BLOCKS, CHILDREN]), read);
    for texture in [DEPTH, BOTH] {
        must.extend([
            format!("rows {texture} false"),
            format!("across {texture}"),
            format!("depths of {texture} alone"),
            format!("depths of {texture} viewed"),
        ]);
    }
    all_met(&met, must);
}

/// The rows whose draws read their targets read one of each format, blended or not.
#[test]
fn the_rows_of_targets_read_each() {
    let met = reached(OWN);
    for kind in 10..13 {
        assert!(met.contains_key(&format!("draw of {kind}")), "{met:#?}");
    }
    for blend in 0..BLENDS.len() {
        assert!(met.contains_key(&format!("own blend {blend}")), "{met:#?}");
    }
    for what in ["own tested", "own masked"] {
        assert!(met.contains_key(what), "{met:#?}");
    }
}

/// The rows of blocks reach each way a block moves, and a step that reads or samples each
/// compressed texture. They and those of children have a draw and a dispatch of each kind of
/// texture that is sampled, whole and through a view, and a dispatch that reads depths beside
/// stencils.
#[test]
fn the_rows_of_blocks_move_and_read_each() {
    let met = reached(BLOCKS);
    for met in [&met, &reached(CHILDREN)] {
        let steps =
            (13..17).flat_map(|kind| ["draw", "kernel"].map(|step| format!("{step} of {kind}")));
        all_met(met, steps.chain([format!("kernel of texture {BOTH}")]));
    }
    for texture in PACKED..PACKED + PACKS.len() {
        all_met(
            &met,
            [
                format!("rows {texture} true"),
                format!("rows {texture} false"),
                format!("across {texture}"),
            ],
        );
        let steps = ["read", "sample"].map(|what| format!("{what} of texture {texture}"));
        assert!(
            steps.iter().any(|what| met.contains_key(what)),
            "no row has one of {steps:?}: {met:#?}"
        );
    }
}

/// The rows of children have passes of one child to four.
#[test]
fn the_rows_of_children_split_their_draws() {
    let met = reached(CHILDREN);
    for children in 0..5 {
        let what = format!("children {children}");
        assert!(met.contains_key(&what), "no row has {what}: {met:#?}");
    }
}

/// Every texel of a block the host writes is known.
#[test]
fn each_block_is_decoded() {
    for salt in [0, 1, 77, 65_535] {
        for at in 0..WORDS {
            let pack = [0, 256, 512].iter().filter(|&&from| from <= at).count() - 1;
            let wide = blocks::WIDE[pack];
            if at % wide != 0 {
                continue;
            }
            let mut block = [0; 4];
            for lane in 0..wide {
                block[lane as usize] = blocks::word_of_a_block(at + lane, salt);
            }
            for texel in 0..16 {
                let texel = blocks::decoded(pack, block, texel % 4, texel / 4);
                assert!(texel.is_some(), "{pack} {block:08x?}");
            }
        }
    }
}

/// No draw reads words of the buffer under a texture behind a draw of its pass that read the texture.
#[test]
fn no_row_reads_words_behind_their_texels() {
    let mut behind = 0;
    for kinds in [COLORS, DEEP, OWN, BLOCKS, CHILDREN] {
        for turn in (0..ROWS).flat_map(|row| turns(row, kinds)) {
            let mut draws = turn
                .sets
                .iter()
                .skip_while(|draw| !draw.reads_laid())
                .skip(1);
            let words = |draw: &Command| {
                matches!(
                    draw,
                    Command::Draw {
                        from: At::Words(UNDER, _),
                        ..
                    }
                )
            };
            behind += draws.clone().count();
            let found = draws.any(words);
            assert!(!found, "{turn:?}");
        }
    }
    assert!(
        behind > 0,
        "no pass draws behind a draw that reads the texture"
    );
}

/// How often the rows of the cases of `every` have each thing, together.
fn reached_by(every: &[Kinds]) -> BTreeMap<String, u32> {
    let mut met: BTreeMap<String, u32> = BTreeMap::new();
    for (what, times) in every.iter().flat_map(|&kinds| reached(kinds)) {
        *met.entry(what).or_default() += times;
    }
    met
}

/// How often the rows of `kinds` have each thing, where more than half of what they leave is known.
fn reached(kinds: Kinds) -> BTreeMap<String, u32> {
    let mut met: BTreeMap<String, u32> = BTreeMap::new();
    let (mut known, mut all) = (0, 0);
    for row in 0..ROWS {
        let turns = turns(row, kinds);
        let held = Held::behind(kinds, &turns).ok().expect("a sound row");
        for words in shown(&held) {
            known += words.iter().flatten().count();
            all += words.len();
        }
        for turn in &turns {
            let mut meets = |what: String| *met.entry(what).or_default() += 1;
            let encoder = turn.drawn.as_ref().expect("a row's encoder");
            match encoder {
                Encoder::Pass {
                    targets,
                    deep,
                    children,
                    ..
                } => {
                    meets(format!("children {children}"));
                    if let Some(deep) = deep {
                        for (image, kept) in deep.planes() {
                            let plane = match image.texture {
                                STENCIL => "stencil",
                                _ => "depth",
                            };
                            meets(format!("{plane} {:?} {}", kept.load, kept.stored));
                        }
                        let texture = deep.into.image.texture;
                        if targets.iter().flatten().count() == 0 {
                            meets(format!("depths of {texture} alone"));
                        }
                        if deep.into.viewed {
                            meets(format!("depths of {texture} viewed"));
                        }
                    }
                    for (format, target) in targets.iter().enumerate() {
                        if let Some(target) = target {
                            meets(format!("{format} {:?} {}", target.load, target.stored));
                            meets(format!("target {}", At::Texels(target.into).kind()));
                            meets(format!("target of {}", target.into.image.texture));
                        }
                    }
                }
                Encoder::Kernels { concurrent } => meets(format!("concurrent {concurrent}")),
                Encoder::Blits => {}
                Encoder::Host { buffer, .. } => meets(format!("host {buffer}")),
                Encoder::Anew(object) => meets(format!("anew {object:?}")),
            }
            for command in &turn.sets {
                match command {
                    Command::Draw {
                        from,
                        blend,
                        masked,
                        keeps,
                        tests,
                        ..
                    } => {
                        meets(format!("draw of {}", from.kind()));
                        if let At::Sampled(from) = from {
                            meets(format!("sample of texture {}", from.image.texture));
                        }
                        if let At::Own(_) = from {
                            meets(format!("own blend {blend}"));
                            if *masked {
                                meets("own masked".into());
                            }
                            if tests.is_some() {
                                meets("own tested".into());
                            }
                        }
                        if let At::Texels(from) = from {
                            meets(format!("draw of texture {}", from.image.texture));
                            meets(format!("read of texture {}", from.image.texture));
                        }
                        if let Some(tests) = tests {
                            let face = &tests.state.front_face_stencil;
                            meets(format!("depth {:?}", tests.state.depth_compare_function));
                            meets(format!("stencil {:?}", face.stencil_compare_function));
                            for operation in [
                                face.stencil_failure_operation,
                                face.depth_failure_operation,
                                face.depth_stencil_pass_operation,
                            ] {
                                meets(format!("operation {operation:?}"));
                            }
                        }
                        meets(format!("blend {blend}"));
                        meets(format!("masked {masked}"));
                        meets(format!("keeps {}", keeps.is_some()));
                        if let (At::Texels(from), Encoder::Pass { targets, .. }) = (from, encoder) {
                            let beside = (targets.iter().flatten())
                                .any(|to| to.into.image.texture == from.image.texture);
                            meets(format!("own texture {beside}"));
                        }
                    }
                    Command::Dispatch { from, into, .. } => {
                        meets(format!("kernel of {}", from.kind()));
                        meets(format!("kernel into {}", into.kind()));
                        if let At::Texels(from) = from {
                            meets(format!("kernel of texture {}", from.image.texture));
                            meets(format!("read of texture {}", from.image.texture));
                        }
                    }
                    Command::Bytes { .. } => meets("bytes".into()),
                    Command::Fill { .. } => meets("fill".into()),
                    Command::Rows { image, inward, .. } => {
                        meets(format!("rows {} {inward}", image.image.texture));
                    }
                    Command::Across { from, .. } => {
                        meets(format!("across {}", from.image.texture));
                    }
                    Command::Mipmaps(texture) => meets(format!("mipmaps {texture}")),
                }
            }
        }
    }
    assert!(2 * known > all, "{known} of {all} are known");
    met
}
