//! The bound over the committed case: Metal's own answer is within it, and a coarser sine is a
//! mismatch where the note alone excuses it.

use super::*;
use crate::observation_contract::words::{
    judge, Families, Family, RecordedNote, Verdict, WordShape,
};
use crate::store::CorpusStore;
use metal2vulkan::pipeline::PrecisionNote;

/// Every word a float that a function feeds, as the case's AIR shows the fast ones.
fn words() -> OutputWords {
    OutputWords::uniform(WordFacts {
        shape: WordShape::Float,
        fed_by: Families::of(&[Family::Function]),
    })
}

#[test]
fn a_fast_sine_outside_metals_bound_is_a_mismatch() {
    let store = CorpusStore::new(metal2vulkan_devtools::validation_dir().join("corpus"));
    let case = store.find_case(CASE).expect("the cases read");
    let case = case.expect("the case is committed");
    let metals = store.read_metal_of_case(&case).expect("the rows read");
    let metal = metals.iter().find(|row| row.case_id == CASE);
    let golden = base64::engine::general_purpose::STANDARD
        .decode(&metal.expect("a Metal row").output_b64)
        .expect("the output decodes");
    let notes = [RecordedNote {
        note: PrecisionNote::NativeTranscendentals,
        writer: true,
    }];
    let judged = |candidate: &[u8], words: OutputWords| {
        judge(&notes, None, &words, &golden, candidate).verdict()
    };

    let metal = bounded(&case, words(), &golden);
    let outside = metal.words.iter().filter(|word| **word != words().word(0));
    assert_eq!(outside.count(), 0, "Metal's own words are within its bound");

    // The sines of `x` on `[-pi, pi]` moved by `error`.
    let moved = |error: f32| {
        let mut candidate = golden.clone();
        let operands = case.buffers[0].bytes_b64.as_deref().expect("the operands");
        let operands = base64::engine::general_purpose::STANDARD.decode(operands);
        for (thread, pair) in floats(&operands.expect("base64")).chunks(2).enumerate() {
            let at = 4 * WORDS_A_THREAD * thread;
            let word: &mut [u8; 4] = (&mut candidate[at..at + 4]).try_into().expect("a word");
            if f64::from(pair[0]).abs() <= PI {
                *word = (f32::from_le_bytes(*word) + error).to_le_bytes();
            }
        }
        candidate
    };
    for (error, verdict) in [
        (1.0 / 16384.0, Verdict::Noted),
        (1.0 / 4096.0, Verdict::Mismatch),
    ] {
        let candidate = moved(error);
        assert_eq!(
            judged(&candidate, words()),
            Verdict::Noted,
            "the note alone"
        );
        let held = bounded(&case, words(), &candidate);
        assert_eq!(judged(&candidate, held), verdict, "a sine moved by {error}");
    }
}
