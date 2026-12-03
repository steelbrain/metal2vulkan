//! Word bounds of the lane moves on chunked vectors (`chunk::move_words`,
//! `chunk::fragment_shuffle_words`, `chunk::bitcast_words`) against what they emit.

use super::*;

/// The word bound of each lane move on a chunked vector covers what it emits, for 64-bit and 32-bit
/// lanes: constant and dynamic (32-bit and 64-bit index) extracts and inserts, shuffles, and word
/// bitcasts of 64-bit lanes to 32-bit lanes and back, at 5, 6, and 8 lanes (chunks of 4 and 1, 4
/// and 2, and two of 4).
#[test]
fn chunked_lane_moves_bound_their_emission() {
    use super::super::chunk::{self, Shape};
    use super::super::ArithStrategy as S;
    use crate::lower::strategy::FamilyStrategy;
    use crate::spirv::serialize::serialize;
    let size = |ins: &[Form], out: Form, body: Body<'_>| -> usize {
        let m = kernel(ins, out, body).expect("build");
        serialize(m).expect("serialize").words.len()
    };
    let check = |what: &str, s: &S, with: usize, without: usize| {
        let bound = s.words() as usize;
        assert!(
            with - without <= bound,
            "{what}: {} words above the kernel, bound {bound}",
            with - without
        );
    };
    for lane in [int(64), int(32)] {
        let four = Shape {
            held: lane.held,
            lanes: 4,
            chunked: false,
        };
        let v4 = vec(lane, 4);
        for n in [5u16, 6, 8] {
            let s = Shape {
                held: lane.held,
                lanes: n,
                chunked: true,
            };
            let what = |m: &str| format!("{m} {lane:?} x {n}");
            let all: Vec<u32> = (0..u32::from(n)).collect();
            // The chunked operand, from the first two (4-lane) operands.
            let make = |fb: &mut FunctionBuilder<'_>, x: &[Value]| {
                chunk::shuffle(fb, four, four, s, &all, &x[..2])
            };
            // Lane 0 of a chunked value, as the kernel's output.
            let first =
                |fb: &mut FunctionBuilder<'_>, v: Value| chunk::extract(fb, s, Some(0), None, &[v]);
            let unmoved = |ins: &[Form]| {
                size(ins, lane, &|fb, x| {
                    let v = make(fb, x)?;
                    first(fb, v)
                })
            };
            // Constant moves of lane 1, which lives in a 4-lane chunk.
            let ins = [v4, v4, lane];
            let kept = size(&ins, lane, &|fb, x| {
                make(fb, x)?;
                Ok(x[2])
            });
            let with = size(&ins, lane, &|fb, x| {
                let v = make(fb, x)?;
                chunk::extract(fb, s, Some(1), None, &[v])
            });
            let extract = S::LaneExtract {
                src: s,
                at: Some(1),
                index: None,
            };
            check(&what("extract"), &extract, with, kept);
            let with = size(&ins, lane, &|fb, x| {
                let v = make(fb, x)?;
                let r = chunk::insert(fb, s, Some(1), None, &[v, x[2]])?;
                first(fb, r)
            });
            let insert = S::LaneInsert {
                dst: s,
                at: Some(1),
                index: None,
            };
            check(&what("insert"), &insert, with, unmoved(&ins));
            // Dynamic moves.
            for index in [int(32), int(64)] {
                let ins = [v4, v4, lane, index];
                let kept = size(&ins, lane, &|fb, x| {
                    make(fb, x)?;
                    Ok(x[2])
                });
                let with = size(&ins, lane, &|fb, x| {
                    let v = make(fb, x)?;
                    chunk::extract(fb, s, None, Some(index), &[v, x[3]])
                });
                let extract = S::LaneExtract {
                    src: s,
                    at: None,
                    index: Some(index),
                };
                check(&what("dynamic extract"), &extract, with, kept);
                let with = size(&ins, lane, &|fb, x| {
                    let v = make(fb, x)?;
                    let r = chunk::insert(fb, s, None, Some(index), &[v, x[2], x[3]])?;
                    first(fb, r)
                });
                let insert = S::LaneInsert {
                    dst: s,
                    at: None,
                    index: Some(index),
                };
                check(&what("dynamic insert"), &insert, with, unmoved(&ins));
            }
            // A shuffle of every lane from both operands.
            let ins = [v4, v4];
            let mask: Box<[u32]> = (0..u32::from(n))
                .map(|i| (i * 5 + 3) % (2 * u32::from(n)))
                .collect();
            let with = size(&ins, lane, &|fb, x| {
                let v = make(fb, x)?;
                let r = chunk::shuffle(fb, s, s, s, &mask, &[v, v])?;
                first(fb, r)
            });
            let shuffle = S::LaneShuffle {
                a: s,
                b: s,
                out: s,
                mask: mask.clone(),
                fragment: false,
            };
            check(&what("shuffle"), &shuffle, with, unmoved(&ins));
            // Word bitcasts of 64-bit lanes to twice as many 32-bit lanes and back.
            if lane.bits() == 64 {
                let words = Shape {
                    held: int(32).held,
                    lanes: 2 * n,
                    chunked: true,
                };
                let with = size(&ins, lane, &|fb, x| {
                    let v = make(fb, x)?;
                    let u = chunk::bitcast(fb, s, words, v)?;
                    let r = chunk::bitcast(fb, words, s, u)?;
                    first(fb, r)
                });
                let there = S::WordBitcast { from: s, to: words };
                let back = S::WordBitcast { from: words, to: s };
                let bound = (there.words() + back.words()) as usize;
                let emitted = with - unmoved(&ins);
                assert!(
                    emitted <= bound,
                    "{}: {emitted} words above the kernel, bound {bound}",
                    what("bitcast and back")
                );
            }
        }
    }
}

/// A shuffle into a simdgroup matrix's fragment (64 lanes held whole) emits no more than its bound,
/// `chunk::fragment_shuffle_words`, for a merge taking lanes 0 and 1 from one operand and the rest
/// from the other, of 32-bit integer and of `float` lanes.
#[test]
fn a_fragment_shuffle_bounds_its_emission() {
    use super::super::chunk::{self, Shape};
    use super::super::ArithStrategy as S;
    use crate::lower::strategy::FamilyStrategy;
    use crate::spirv::serialize::serialize;
    let size = |ins: &[Form], out: Form, body: Body<'_>| -> usize {
        let m = kernel(ins, out, body).expect("build");
        serialize(m).expect("serialize").words.len()
    };
    for lane in [int(32), float(32)] {
        let four = Shape {
            held: lane.held,
            lanes: 4,
            chunked: false,
        };
        let s = Shape {
            held: lane.held,
            lanes: 64,
            chunked: true,
        };
        let v4 = vec(lane, 4);
        let ins = [v4, v4];
        let spread: Vec<u32> = (0..64).map(|i| i % 8).collect();
        let make = |fb: &mut FunctionBuilder<'_>, x: &[Value]| {
            chunk::shuffle(fb, four, four, s, &spread, &x[..2])
        };
        let first =
            |fb: &mut FunctionBuilder<'_>, v: Value| chunk::extract(fb, s, Some(0), None, &[v]);
        let without = size(&ins, lane, &|fb, x| {
            let v = make(fb, x)?;
            first(fb, v)
        });
        let mask: Box<[u32]> = [0, 1].into_iter().chain(66..128).collect();
        let with = size(&ins, lane, &|fb, x| {
            let v = make(fb, x)?;
            let r = chunk::shuffle_fragment(fb, s, s, s, &mask, &[v, v])?;
            first(fb, r)
        });
        let strategy = S::LaneShuffle {
            a: s,
            b: s,
            out: s,
            mask,
            fragment: true,
        };
        let bound = strategy.words() as usize;
        assert!(
            with - without <= bound,
            "{lane:?}: {} words above the kernel, bound {bound}",
            with - without
        );
    }
}
