//! Words read behind texels of the same bytes, and texels behind words, in one pass.
//!
//! A texture lies over a buffer. A draw reads some of its texels, and the next draw of the pass
//! reads words of the buffer, some of them those very bytes, or the other way round. Nothing on the
//! GPU writes them, so both reads are of what the host wrote, and neither draw waits for the other.
//!
//! | row | the two draws |
//! |---|---|
//! | `in-one-pass` | texels, then words, in one pass |
//! | `in-a-pass-each` | the same in a pass each |
//! | `texels-last` | words, then texels, in one pass |
//!
//! Each row makes its command buffer [`TIMES`] times, over new objects each time, and shows
//! `as-written`: whether every one of them left what the case works out.

use super::table::{right, Table};
use super::*;

/// How often a row makes its command buffer. With no barrier between the two draws a Radeon RX 550
/// reads words behind texels wrong in three of four of them, and the row's answer is one of all of them, so that it
/// is the same in every run.
const TIMES: usize = 12;

/// The row of the lot whose objects these are: its buffer under the texture is shared.
const LIKE: u32 = 24;

pub(super) fn words_behind_texels(b: &mut Bench<'_>) {
    let rows = [
        ("in-one-pass", false, false),
        ("in-a-pass-each", true, false),
        ("texels-last", false, true),
    ];
    for (row, apart, last) in rows {
        b.row(row, |b| {
            let turns = turns(apart, last);
            let held = Held::behind(COLORS, &turns).ok();
            let held = held.expect("the draws read what is known");
            let mut as_written = true;
            for _ in 0..TIMES {
                let left = Table::new(b, LIKE, COLORS)?.left(b, &turns, &held)?;
                as_written &= left == right(&held);
            }
            b.shows_value("as-written", Value::Bool(as_written));
            Ok(())
        });
    }
}

/// The two draws, into a target of words: texels of rows 1 to 6 of the texture, and 256 words from
/// one in its row 2 on. Where the texels come `last`, all of them.
fn turns(apart: bool, last: bool) -> Vec<Turn> {
    let draw = |from, area| Command::Draw {
        from,
        told: None,
        salt: 0,
        blend: 0,
        masked: false,
        area,
        keeps: None,
        tests: None,
    };
    let into = Image {
        texture: 2,
        level: 0,
        slice: 0,
    };
    let laid = Bound {
        image: Image::LAID,
        viewed: true,
    };
    let part = Area {
        origin: [1; 2],
        size: [10, 6],
    };
    let words = draw(At::Words(UNDER, 2 * PITCH + 40), Area::whole(into));
    let draws = match last {
        false => [draw(At::Texels(laid), part), words],
        true => [words, draw(At::Texels(laid), Area::whole(into))],
    };
    let target = Target {
        into: Bound {
            image: into,
            viewed: true,
        },
        load: LoadAction::Clear,
        clear: [0; 4],
        stored: true,
    };
    let passes = match apart {
        true => draws.chunks(1),
        false => draws.chunks(2),
    };
    (passes.enumerate())
        .map(|(at, sets)| Turn {
            at: at as u32,
            begins: at == 0,
            sets: sets.to_vec(),
            drawn: Some(Encoder::Pass {
                level: 0,
                targets: [None, None, Some(target)],
                deep: None,
                children: 0,
            }),
        })
        .collect()
}
