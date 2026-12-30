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

/// The rows of barriers have vertex functions that store into and read from each kind of place, each
/// kind of barrier, and behind one a draw of each stage that reads what they stored; draws like the one
/// before but for their bytes, on either side of a barrier; and those of three queues too.
#[test]
fn the_rows_of_barriers_store_and_read_behind_them() {
    for kinds in [BARRIERS, QUEUES] {
        let met = reached(kinds);
        let mut must: Vec<String> = Vec::new();
        must.extend((0..8).map(|kind| format!("store of {kind}")));
        must.extend((1..8).map(|kind| format!("store into {kind}")));
        must.extend([3, 6, 7].map(|kind| format!("told of {kind}")));
        for before in ["Both", "Vertices", "Fragments"] {
            must.push(format!("barrier before {before}"));
        }
        for of in ["buffers", "textures", "both", "named"] {
            must.push(format!("barrier of {of}"));
        }
        for reader in ["store", "told", "draw"] {
            must.push(format!("{reader} of what a store wrote"));
        }
        must.extend(["draw", "store"].map(|what| format!("{what} again behind a barrier")));
        must.extend(["draw", "store"].map(|what| format!("{what} again")));
        all_met(&met, must);
    }
}

/// The rows of tables find each kind of what a step reads and writes there.
#[test]
fn the_rows_of_tables_reach_each_kind() {
    let met = reached(TABLES);
    let steps = (0..8).flat_map(|kind| ["draw", "kernel"].map(|step| format!("{step} of {kind}")));
    let into = (1..8).map(|kind| format!("kernel into {kind}"));
    all_met(&met, steps.chain(into).chain(["keeps true".to_owned()]));
    // No pass turns back to how it read the bytes under a texture first, and none with one table
    // turns at all; some pass turns once.
    let mut turned = 0;
    let rows = (0..ROWS).flat_map(|row| {
        let kinds = TABLES.of_row(row);
        turns(row, kinds)
            .into_iter()
            .map(move |turn| (kinds.one_table(), turn))
    });
    for (one, turn) in rows {
        let mut ways: Vec<bool> = (turn.sets.iter())
            .filter_map(|command| match command {
                Command::Draw { from, .. } => from.is_under(),
                _ => None,
            })
            .collect();
        ways.dedup();
        let most = if one == Some(true) { 1 } else { 2 };
        assert!(ways.len() <= most, "{turn:?}");
        turned += u32::from(ways.len() == 2);
    }
    assert!(turned > 0, "no pass reads the bytes both ways");
}

/// Behind the barriers of a row, the runtime does each of the two things it does at one: it ends the
/// rendering around a barrier where a draw stored, and orders a read of a target inside it.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
#[test]
fn the_rows_of_barriers_end_a_rendering_and_order_inside_one() {
    use crate::device::Venues;
    use crate::rt_side::{RtDevice, RtSide};
    let venue = match cfg!(m2v_gpu) {
        true => Venues::Gpu,
        false => Venues::Cpu,
    };
    let device = RtDevice::open(venue).unwrap();
    let mut both = 0;
    for row in 0..ROWS {
        let before = device.device().counters().metrics();
        let mut sites = crate::transcript::Sites::default();
        crate::scene::on_side(&mut RtSide::new(&device), &mut sites, |b| {
            a_row(b, row, BARRIERS);
        });
        let after = device.device().counters().metrics();
        let ended = after.rendering_interrupts - before.rendering_interrupts;
        let inside = after.in_pass_barriers - before.in_pass_barriers;
        println!("row {row}: {ended} renderings ended, {inside} barriers inside one");
        assert!(ended > 0, "row {row}");
        both += u32::from(inside > 0);
    }
    assert!(
        both > ROWS / 3,
        "{both} rows have a barrier inside a rendering"
    );
}

/// The encoders of three queues wait for one another often, in the middle of a command buffer where
/// the command buffers are committed behind the last; and each queue has some of every row.
#[test]
fn the_rows_of_three_queues_wait_for_one_another() {
    for row in 0..ROWS {
        let turns = turns(row, QUEUES);
        for at_once in [false, true] {
            let orders = queues::Orders::of(row, &turns, at_once);
            let [waits, middles] = orders.counted();
            assert!(waits > 3, "{row}: {waits}");
            assert!(at_once || middles > 1, "{row}: {middles}");
            let mut works = [0; 3];
            let placed = orders.placed(&turns, |_| Ok(None));
            for (queue, _) in placed.unwrap_or_else(|why| panic!("{}", why.stopped())) {
                works[queue] += 1;
            }
            assert!(works.iter().all(|&works| works > 0), "{row}: {works:?}");
        }
    }
}

/// In the rows of places each of the resources of the heap takes a place another was in, and is read
/// there; and what is left is known in part.
#[test]
fn the_rows_of_places_take_each_by_turns() {
    let mut taken = Vec::new();
    for row in 0..ROWS {
        let kinds = PLACES.of_row(row);
        let turns = turns(row, kinds);
        let mut held = Held::new(kinds);
        for turn in &turns {
            let encoder = turn.drawn.as_ref().expect("a row's encoder");
            let before = held.holders.taken;
            let sound = held.takes(encoder, &turn.sets).is_ok();
            assert!(sound, "{row}: {turn:?}");
            if held.holders.taken > before {
                taken.extend(queues::Touched::of(encoder, &turn.sets).written());
            }
        }
        assert!(held.holders.taken > 3, "row {row}: {}", held.holders.taken);
    }
    let textures = [CODES, FLOATS, 2, LOOSE, DEPTH, BOTH].map(queues::Unit::Texture);
    let buffers = [PRIVATE, UNDER].map(queues::Unit::Buffer);
    for unit in textures.into_iter().chain(buffers) {
        assert!(taken.contains(&unit), "{unit:?}");
    }
    let met = reached(PLACES);
    let kinds = (0..13).map(|kind| format!("draw of {kind}"));
    all_met(
        &met,
        kinds.chain((0..8).map(|kind| format!("store of {kind}"))),
    );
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

/// Passes read the bytes under a texture as words behind their texels and as texels behind their
/// words, and no draw reads them both ways itself.
#[test]
fn rows_read_the_bytes_under_a_texture_both_ways() {
    let mut met = [0; 2];
    for kinds in [COLORS, BARRIERS, QUEUES, PLACES] {
        for turn in (0..ROWS).flat_map(|row| turns(row, kinds)) {
            // Whether a draw of the pass read them as texels, and whether one did as words.
            let mut seen = [false; 2];
            for command in &turn.sets {
                let (from, told) = match *command {
                    Command::Draw { from, told, .. } => (from, told),
                    Command::Store { from, .. } => (from, None),
                    _ => continue,
                };
                assert!(!from.both_ways(told), "{turn:?}");
                let texels = from.is_laid();
                let words = [Some(from), told.map(|(at, _)| at)]
                    .into_iter()
                    .flatten()
                    .any(|at| matches!(at, At::Words(UNDER, _)));
                met[0] += u32::from(words && seen[0]);
                met[1] += u32::from(texels && seen[1]);
                seen[0] |= texels;
                seen[1] |= words;
            }
        }
    }
    assert!(met.iter().all(|met| *met > 0), "{met:?}");
}

/// What the draws of a pass do behind its stores and its barriers: which read a place one stored, and
/// which are the one before again.
fn behind_stores(commands: &[Command]) -> Vec<String> {
    let mut met = Vec::new();
    let mut stored: Vec<Option<Memory>> = Vec::new();
    // The last draw and the last store, and whether a barrier came since.
    let mut last: [Option<(Command, bool)>; 2] = [None; 2];
    for command in commands {
        let mut reads = |what: &str, at: At| {
            if at.memory().is_some() && stored.contains(&at.memory()) {
                met.push(format!("{what} of what a store wrote"));
            }
        };
        let (at, what, bare) = match *command {
            Command::Draw { from, told, .. } => {
                reads("draw", from);
                told.into_iter().for_each(|(at, _)| reads("told", at));
                (0, "draw", bare(command))
            }
            Command::Store { from, into, .. } => {
                reads("store", from);
                stored.push(into.memory());
                (1, "store", bare(command))
            }
            Command::Barrier { .. } => {
                last.iter_mut()
                    .flatten()
                    .for_each(|(_, since)| *since = true);
                continue;
            }
            _ => continue,
        };
        if let Some((held, since)) = last[at] {
            if held == bare {
                met.push(format!(
                    "{what} again{}",
                    if since { " behind a barrier" } else { "" }
                ));
            }
        }
        last[at] = Some((bare, false));
    }
    met
}

/// `command` without what it states in bytes and by its scissor.
fn bare(command: &Command) -> Command {
    let place = |at| match at {
        At::Words(buffer, _) => At::Words(buffer, 0),
        at => at,
    };
    let nowhere = Area {
        origin: [0; 2],
        size: [0; 2],
    };
    match *command {
        Command::Draw {
            from,
            told,
            blend,
            masked,
            tests,
            keeps,
            ..
        } => Command::Draw {
            from: place(from),
            told: told.map(|(at, _)| (place(at), [0; 2])),
            salt: 0,
            blend,
            masked,
            area: nowhere,
            keeps,
            tests,
        },
        Command::Store { from, into, .. } => Command::Store {
            from: place(from),
            salt: 0,
            into: place(into),
            area: nowhere,
        },
        command => command,
    }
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
        let kinds = kinds.of_row(row);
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
            for what in behind_stores(&turn.sets) {
                meets(what);
            }
            for command in &turn.sets {
                match command {
                    Command::Draw {
                        from,
                        told,
                        blend,
                        masked,
                        keeps,
                        tests,
                        ..
                    } => {
                        meets(format!("draw of {}", from.kind()));
                        if let Some((at, _)) = told {
                            meets(format!("told of {}", at.kind()));
                        }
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
                    Command::Store { from, into, .. } => {
                        meets(format!("store of {}", from.kind()));
                        meets(format!("store into {}", into.kind()));
                    }
                    Command::Barrier { of, before } => {
                        meets(format!("barrier before {before:?}"));
                        let of = match of {
                            Ordered::Named(_) => "named",
                            Ordered::Scope {
                                buffers: true,
                                textures: true,
                            } => "both",
                            Ordered::Scope { buffers: true, .. } => "buffers",
                            Ordered::Scope { .. } => "textures",
                        };
                        meets(format!("barrier of {of}"));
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
    // A resource whose place another took holds nothing.
    let least = if kinds.places.is_some() { 8 } else { 2 };
    assert!(least * known > all, "{known} of {all} are known");
    met
}
