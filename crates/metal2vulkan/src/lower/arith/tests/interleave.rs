//! The bit interleave ([`super::super::interleave`]) of every word against its definition: each
//! single bit, the edges and pseudo-random words, taken apart and put together.

use super::*;
use crate::lower::arith::interleave::{deinterleave, interleave, pair};

/// Bit `i` of `x` at bit `2i`.
fn even(x: u64, half: u8) -> u64 {
    (0..half).fold(0, |w, i| w | (x >> i & 1) << (2 * i))
}

#[test]
fn a_word_interleaves_its_pair_and_gives_it_back() {
    for bits in [16u8, 32, 64] {
        let (word, half) = (int(bits), bits / 2);
        let halves = pair(word);
        assert_eq!(halves, vec(int(half), 2));
        let ones = mask(half);
        let mut rng = Rng(0x5EED_1EAF ^ u64::from(bits));
        let mut pairs: Vec<[u64; 2]> = vec![[0, 0], [ones, 0], [0, ones], [ones, ones]];
        pairs.extend((0..half).flat_map(|i| [[1 << i, 0], [0, 1 << i]]));
        pairs.extend((0..64).map(|_| [rng.next() & ones, rng.next() & ones]));
        let joined = |[x, y]: [u64; 2]| even(x, half) | even(y, half) << 1;

        let cases: Vec<Case> = pairs.iter().map(|p| vec![p.to_vec()]).collect();
        check(
            &format!("interleave to {bits} bits"),
            &[halves],
            word,
            &|fb, x| interleave(fb, word, x[0]),
            &cases,
            &|c| Some(vec![joined([c[0][0], c[0][1]])]),
            false,
        );
        let words: Vec<Case> = pairs.iter().map(|p| vec![vec![joined(*p)]]).collect();
        check(
            &format!("deinterleave of {bits} bits"),
            &[word],
            halves,
            &|fb, x| deinterleave(fb, word, x[0]),
            &words,
            &|c| {
                let at = words.iter().position(|w| w == c)?;
                Some(pairs[at].to_vec())
            },
            false,
        );
    }
}
